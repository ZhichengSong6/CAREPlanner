#include <thread>
#include <chrono>
#include <cmath>
#include <signal.h>
#include <pthread.h>
extern "C" __attribute__((noinline)) void busy(){volatile double v=1.;auto end=std::chrono::steady_clock::now()+std::chrono::seconds(13);while(std::chrono::steady_clock::now()<end)v=std::sin(v)+1.;}
int main(){std::thread t([]{sigset_t all;sigfillset(&all);pthread_sigmask(SIG_BLOCK,&all,nullptr);busy();});busy();t.join();}
