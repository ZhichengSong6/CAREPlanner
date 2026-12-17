/*
 * SPD-4 S0 Ultra-Low-Overhead /proc Thread Sampler (compiled C, ~0.01 cores at 20 Hz).
 * Read-only external observation of /proc/<pid>/task/<tid>/{schedstat,stat,status}
 * and /proc/stat (procs_running at 10 Hz). Never touches or pauses the target process.
 *
 * Optimization: caches per-tid (run_ns, wait_ns, slices, state, cpu, v_sw, nv_sw, comm)
 * and skips re-reading stat/status when schedstat is strictly unchanged and prev state != 'R'
 * (a sleeping thread whose schedstat has not changed cannot have changed cpu/ctxt_switches).
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t g_stop = 0;

static void handle_sig(int sig) {
    (void)sig;
    g_stop = 1;
}

static inline uint64_t mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static ssize_t read_small_file(const char *path, char *buf, size_t cap) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    ssize_t n = read(fd, buf, cap - 1);
    close(fd);
    if (n < 0) return -1;
    buf[n] = '\0';
    return n;
}

static ssize_t read_small_at(int dirfd, const char *rel, char *buf, size_t cap) {
    int fd = openat(dirfd, rel, O_RDONLY);
    if (fd < 0) return -1;
    ssize_t n = read(fd, buf, cap - 1);
    close(fd);
    if (n < 0) return -1;
    buf[n] = '\0';
    return n;
}

#define CACHE_CAP 2048

typedef struct {
    int tid;
    int valid;
    unsigned long long run_ns;
    unsigned long long wait_ns;
    unsigned long long slices;
    char state;
    int cpu;
    long v_sw;
    long nv_sw;
    char comm[32];
} TidCache;

static TidCache g_cache[CACHE_CAP];

static TidCache *cache_get(int tid) {
    unsigned idx = ((unsigned)tid * 2654435761u) & (CACHE_CAP - 1);
    for (int p = 0; p < 16; p++) {
        TidCache *c = &g_cache[(idx + (unsigned)p) & (CACHE_CAP - 1)];
        if (!c->valid || c->tid == tid) {
            return c;
        }
    }
    return &g_cache[idx];
}

static int find_pid_by_substr(const char *substr, uid_t my_uid) {
    DIR *d = opendir("/proc");
    if (!d) return -1;
    struct dirent *de;
    char path[256];
    char cmd[2048];
    int found = -1;
    while ((de = readdir(d)) != NULL) {
        if (!isdigit((unsigned char)de->d_name[0])) continue;
        int pid = atoi(de->d_name);
        if (pid <= 1) continue;
        snprintf(path, sizeof(path), "/proc/%d", pid);
        struct stat st;
        if (stat(path, &st) != 0 || st.st_uid != my_uid) continue;
        snprintf(path, sizeof(path), "/proc/%d/cmdline", pid);
        ssize_t n = read_small_file(path, cmd, sizeof(cmd));
        if (n <= 0) continue;
        for (ssize_t i = 0; i < n; i++) {
            if (cmd[i] == '\0') cmd[i] = ' ';
        }
        cmd[n] = '\0';
        if (strstr(cmd, "spd4_proc_sampler") != NULL) continue;
        if (strstr(cmd, "bash -lc") != NULL) continue;
        if (strstr(cmd, substr) != NULL) {
            found = pid;
            break;
        }
    }
    closedir(d);
    return found;
}

static void sample_proc_stat_sys(FILE *out, uint64_t t_ns) {
    char buf[16384];
    ssize_t n = read_small_file("/proc/stat", buf, sizeof(buf));
    if (n <= 0) return;
    long pr = -1, pb = -1;
    char *p = strstr(buf, "\nprocs_running ");
    if (p) pr = strtol(p + 15, NULL, 10);
    p = strstr(buf, "\nprocs_blocked ");
    if (p) pb = strtol(p + 15, NULL, 10);
    if (pr >= 0) {
        fprintf(out, "S %llu %ld %ld\n", (unsigned long long)t_ns, pr, pb);
    }
}

static void sample_target_threads(FILE *out, int pid, uint64_t t_ns) {
    char tdir_path[128];
    snprintf(tdir_path, sizeof(tdir_path), "/proc/%d/task", pid);
    DIR *d = opendir(tdir_path);
    if (!d) return;
    int dfd = dirfd(d);
    struct dirent *de;
    char rel[64];
    char buf[4096];

    while ((de = readdir(d)) != NULL) {
        if (!isdigit((unsigned char)de->d_name[0])) continue;
        int tid = atoi(de->d_name);

        /* 1. schedstat: run_ns wait_ns slices */
        snprintf(rel, sizeof(rel), "%d/schedstat", tid);
        if (read_small_at(dfd, rel, buf, sizeof(buf)) <= 0) continue;
        unsigned long long run_ns = 0, wait_ns = 0, slices = 0;
        if (sscanf(buf, "%llu %llu %llu", &run_ns, &wait_ns, &slices) < 2) continue;

        TidCache *c = cache_get(tid);
        int unchanged = (c->valid && c->tid == tid &&
                         c->run_ns == run_ns && c->wait_ns == wait_ns &&
                         c->slices == slices && c->state != 'R');

        if (!unchanged) {
            /* 2. stat: comm, state, processor (field 39 -> 36th token after ') ') */
            snprintf(rel, sizeof(rel), "%d/stat", tid);
            if (read_small_at(dfd, rel, buf, sizeof(buf)) <= 0) continue;
            char *lp = strchr(buf, '(');
            char *rp = strrchr(buf, ')');
            if (!lp || !rp || rp <= lp) continue;
            size_t clen = (size_t)(rp - lp - 1);
            if (clen >= sizeof(c->comm)) clen = sizeof(c->comm) - 1;
            memcpy(c->comm, lp + 1, clen);
            c->comm[clen] = '\0';
            for (size_t i = 0; i < clen; i++) {
                if (c->comm[i] == ' ' || c->comm[i] == '\t' || c->comm[i] == '\n') c->comm[i] = '_';
            }
            char *q = rp + 2;
            c->state = *q;
            int cpu = -1;
            int field = 0;
            while (*q) {
                if (field == 36) {
                    cpu = (int)strtol(q, NULL, 10);
                    break;
                }
                while (*q && *q != ' ') q++;
                while (*q == ' ') q++;
                field++;
            }
            c->cpu = cpu;

            /* 3. status: voluntary & nonvoluntary ctxt switches */
            snprintf(rel, sizeof(rel), "%d/status", tid);
            long v_sw = -1, nv_sw = -1;
            if (read_small_at(dfd, rel, buf, sizeof(buf)) > 0) {
                char *vp = strstr(buf, "voluntary_ctxt_switches:");
                if (vp) v_sw = strtol(vp + 24, NULL, 10);
                char *nvp = strstr(buf, "nonvoluntary_ctxt_switches:");
                if (nvp) nv_sw = strtol(nvp + 27, NULL, 10);
            }
            c->v_sw = v_sw;
            c->nv_sw = nv_sw;
            c->tid = tid;
            c->valid = 1;
            c->run_ns = run_ns;
            c->wait_ns = wait_ns;
            c->slices = slices;
        }

        fprintf(out, "T %llu %d %c %d %llu %llu %ld %ld %s\n",
                (unsigned long long)t_ns, tid, c->state, c->cpu,
                c->run_ns, c->wait_ns, c->v_sw, c->nv_sw, c->comm);
    }
    closedir(d);
}

static double read_self_cpu_s(void) {
    char buf[4096];
    if (read_small_file("/proc/self/stat", buf, sizeof(buf)) <= 0) return -1.0;
    char *rp = strrchr(buf, ')');
    if (!rp) return -1.0;
    char *q = rp + 2;
    long ut = 0, st = 0;
    int field = 0;
    while (*q) {
        if (field == 11) ut = strtol(q, NULL, 10);
        else if (field == 12) { st = strtol(q, NULL, 10); break; }
        while (*q && *q != ' ') q++;
        while (*q == ' ') q++;
        field++;
    }
    long tck = sysconf(_SC_CLK_TCK);
    return (tck > 0) ? ((double)(ut + st) / (double)tck) : -1.0;
}

int main(int argc, char **argv) {
    int target_pid = -1;
    const char *match_str = NULL;
    const char *out_path = NULL;
    int hz = 20;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--pid") == 0 && i + 1 < argc) {
            target_pid = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--match") == 0 && i + 1 < argc) {
            match_str = argv[++i];
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (strcmp(argv[i], "--hz") == 0 && i + 1 < argc) {
            hz = atoi(argv[++i]);
        }
    }
    if (!out_path || (target_pid <= 0 && !match_str)) {
        fprintf(stderr, "Usage: %s (--pid PID | --match SUBSTR) --out PATH [--hz 20]\n", argv[0]);
        return 2;
    }

    signal(SIGTERM, handle_sig);
    signal(SIGINT, handle_sig);

    FILE *out = fopen(out_path, "w");
    if (!out) {
        perror("fopen");
        return 1;
    }
    setvbuf(out, NULL, _IOFBF, 1 << 16);

    uid_t my_uid = getuid();
    uint64_t t_start = mono_ns();
    uint64_t period_ns = 1000000000ULL / (uint64_t)(hz > 0 ? hz : 20);
    uint64_t tick = 0;

    while (!g_stop) {
        uint64_t now = mono_ns();
        if (target_pid <= 0 && match_str && (tick % 4 == 0)) {
            target_pid = find_pid_by_substr(match_str, my_uid);
            if (target_pid > 0) {
                memset(g_cache, 0, sizeof(g_cache));
                fprintf(out, "P %llu %d\n", (unsigned long long)now, target_pid);
            }
        }
        if (target_pid > 0) {
            char pchk[64];
            snprintf(pchk, sizeof(pchk), "/proc/%d", target_pid);
            if (access(pchk, F_OK) != 0) {
                if (match_str) target_pid = -1;
                else break;
            } else {
                sample_target_threads(out, target_pid, now);
            }
        }
        if (tick % 2 == 0) {
            sample_proc_stat_sys(out, now);
        }
        tick++;
        uint64_t target_next = t_start + tick * period_ns;
        uint64_t after = mono_ns();
        if (target_next > after) {
            uint64_t rem = target_next - after;
            struct timespec req;
            req.tv_sec = (time_t)(rem / 1000000000ULL);
            req.tv_nsec = (long)(rem % 1000000000ULL);
            nanosleep(&req, NULL);
        }
    }

    double wall_s = (double)(mono_ns() - t_start) / 1e9;
    double cpu_s = read_self_cpu_s();
    double cores = (wall_s > 0.05 && cpu_s >= 0.0) ? (cpu_s / wall_s) : 0.0;
    fprintf(out, "M %.4f %.4f %.5f\n", wall_s, cpu_s, cores);
    fclose(out);
    return 0;
}
