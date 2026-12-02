#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <atomic>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <pthread.h>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <time.h>
#include <ucontext.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>
// Separate measurement only. Handler records the interrupted instruction pointer;
// no allocation, locking, symbol lookup, unwinding or Gazebo calls in a signal.
struct Sample { uint64_t tid,pc; };
static int output_fd=-1;static std::atomic<unsigned> dropped{0},overruns{0};
// ROS blocks all signals in its poll thread. Only the reserved diagnostic
// signal is left unblocked; every application signal keeps its original mask.
extern "C" int pthread_sigmask(int how,const sigset_t* set,sigset_t* old) noexcept {
 using Fn=int(*)(int,const sigset_t*,sigset_t*);static Fn real=reinterpret_cast<Fn>(dlsym(RTLD_NEXT,"pthread_sigmask"));
 const char* enabled=getenv("CARE_DIAG_CPU_PROFILE");
 if(set&&enabled&&strcmp(enabled,"true")==0&&(how==SIG_BLOCK||how==SIG_SETMASK)){
  sigset_t adjusted=*set;sigdelset(&adjusted,SIGRTMIN+10);return real(how,&adjusted,old);
 }
 return real(how,set,old);
}
extern "C" int sigprocmask(int how,const sigset_t* set,sigset_t* old) noexcept {
 using Fn=int(*)(int,const sigset_t*,sigset_t*);static Fn real=reinterpret_cast<Fn>(dlsym(RTLD_NEXT,"sigprocmask"));
 const char* enabled=getenv("CARE_DIAG_CPU_PROFILE");
 if(set&&enabled&&strcmp(enabled,"true")==0&&(how==SIG_BLOCK||how==SIG_SETMASK)){
  sigset_t adjusted=*set;sigdelset(&adjusted,SIGRTMIN+10);return real(how,&adjusted,old);
 }
 return real(how,set,old);
}
static void sample_handler(int,siginfo_t* info,void* context){
 if(info&&info->si_code==SI_TIMER&&info->si_overrun>0)overruns.fetch_add(info->si_overrun,std::memory_order_relaxed);
 auto* u=static_cast<ucontext_t*>(context);
 Sample s{static_cast<uint64_t>(syscall(SYS_gettid)),static_cast<uint64_t>(u->uc_mcontext.gregs[REG_RIP])};
 if(syscall(SYS_write,output_fd,&s,sizeof(s))!=sizeof(s))dropped.fetch_add(1,std::memory_order_relaxed);
}
static std::map<int,long> ticks(){
 std::map<int,long> result;DIR* d=opendir("/proc/self/task");if(!d)return result;
 while(auto* e=readdir(d)){
  int tid=atoi(e->d_name);if(!tid)continue;
  std::ifstream in(std::string("/proc/self/task/")+e->d_name+"/stat");std::string s;std::getline(in,s);
  auto end=s.rfind(") ");if(end==std::string::npos)continue;
  s=s.substr(end+2);std::vector<std::string> fields;size_t start=0;
  while(start<s.size()){auto next=s.find(' ',start);fields.push_back(s.substr(start,next-start));if(next==std::string::npos)break;start=next+1;}
  if(fields.size()>12)result[tid]=std::stol(fields[11])+std::stol(fields[12]);
 }
 closedir(d);return result;
}
static void run(){
 const char* base=getenv("CARE_DIAG_CPU_PROFILE_OUT");const char* arm=getenv("CARE_DIAG_CPU_PROFILE_ARM");
 if(!base||!arm)return;
 std::string dir(base); // Parent creates directory before starting this process.
 auto begin=std::chrono::steady_clock::now();bool armed=false;
 while(std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count()<150.){
  std::ifstream in(arm);std::string s;while(std::getline(in,s))if(!s.empty()&&s[0]>='0'&&s[0]<='9'){armed=true;break;}
  if(armed)break;std::this_thread::sleep_for(std::chrono::milliseconds(100));
 }
 if(!armed)return;
 auto first=ticks();std::this_thread::sleep_for(std::chrono::seconds(1));auto last=ticks();
 std::vector<std::pair<long,int>> order;for(auto v:last)order.push_back({v.second-first[v.first],v.first});
 std::sort(order.begin(),order.end(),std::greater<std::pair<long,int>>());
 struct sigaction before{};int sig=SIGRTMIN+10;sigaction(sig,nullptr,&before);
 if(before.sa_handler!=SIG_DFL){std::ofstream(dir+"/error.txt")<<"signal already owned\n";return;}
 output_fd=open((dir+"/pcs.bin").c_str(),O_CREAT|O_WRONLY|O_TRUNC|O_CLOEXEC,0644);if(output_fd<0)return;
 syscall(SYS_gettid);syscall(SYS_write,output_fd,"",0);
 struct sigaction action{};sigemptyset(&action.sa_mask);action.sa_flags=SA_SIGINFO|SA_RESTART;action.sa_sigaction=sample_handler;sigaction(sig,&action,nullptr);
 std::vector<timer_t> timers;std::ofstream meta(dir+"/metadata.json");meta<<"{\"pid\":"<<getpid()<<",\"selected\":[";
 for(size_t i=0;i<std::min<size_t>(2,order.size());++i){
  int tid=order[i].second;struct sigevent ev{};ev.sigev_notify=SIGEV_THREAD_ID;ev.sigev_signo=sig;ev._sigev_un._tid=tid;
  clockid_t clock=static_cast<clockid_t>((~static_cast<unsigned>(tid)<<3)|4u);timer_t timer{};int ok=timer_create(clock,&ev,&timer);int error=ok?errno:0;
  if(!ok){itimerspec interval{};interval.it_value.tv_nsec=5000000;interval.it_interval.tv_nsec=5000000;if(timer_settime(timer,0,&interval,nullptr))error=errno;else timers.push_back(timer);}
  if(i)meta<<',';meta<<"{\"tid\":"<<tid<<",\"selection_cpu_ticks\":"<<order[i].first<<",\"timer_errno\":"<<error<<'}';
 }
 meta<<"],\"cpu_sample_period_s\":0.005,\"wall_window_s\":10}";meta.close();
 {std::ifstream in("/proc/self/maps");std::ofstream out(dir+"/maps.txt");out<<in.rdbuf();}
 auto measured=std::chrono::steady_clock::now();std::this_thread::sleep_for(std::chrono::seconds(10));
 for(auto t:timers)timer_delete(t);std::this_thread::sleep_for(std::chrono::milliseconds(20));
 // Do not close a potentially interrupted handler's fd; process owns its lifetime.
 std::ofstream done(dir+"/completed.json");done<<"{\"duration_wall_s\":"<<std::chrono::duration<double>(std::chrono::steady_clock::now()-measured).count()<<",\"dropped\":"<<dropped.load()<<",\"timer_overruns\":"<<overruns.load()<<",\"completed\":true}";
}
__attribute__((constructor)) static void start(){const char* x=getenv("CARE_DIAG_CPU_PROFILE");if(x&&std::string(x)=="true")std::thread(run).detach();}
