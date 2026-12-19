#include <nncase/runtime/interpreter.h>
#include <nncase/runtime/runtime_tensor.h>
#include "session_options.h"
#include "gray_panel.h"
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <time.h>
extern "C" {
#include "k_pm_ioctl.h"
}
using namespace nncase;using namespace nncase::runtime;
static constexpr char DIR[]="/sharefs/srtp_clean/demo_last640_20261124";
class Network {
 interpreter net;runtime_tensor input,output;
public:
 Network(){std::ifstream f(std::string(DIR)+"/last640.kmodel",std::ios::binary);if(!f)throw std::runtime_error("model missing");net.load_model(f).expect("model load");
  if(net.inputs_size()!=1||net.outputs_size()!=1||net.input_shape(0)!=dims_t({1,3,640,640})||net.output_shape(0)!=dims_t({1,84,8400})||net.input_desc(0).datatype!=dt_uint8||net.output_desc(0).datatype!=dt_float32)throw std::runtime_error("model ABI shape");
  input=hrt::create(dt_uint8,net.input_shape(0),hrt::pool_shared).expect("input alloc");output=hrt::create(dt_float32,net.output_shape(0),hrt::pool_shared).expect("output alloc");net.input_tensor(0,input).expect("input bind");net.output_tensor(0,output).expect("output bind");puts("SINGLE_MODEL_READY last640 shape1x84x8400");
 }
 uint64_t measure(unsigned iteration) {
  net.run().expect("inference");
  hrt::sync(output,sync_invalidate,true).expect("output invalidate");
  auto map=hrt::map(output,map_read).expect("output map");
  const auto *data=reinterpret_cast<const unsigned char*>(map.buffer().data());
  uint64_t digest=14695981039346656037ULL;
  for(size_t i=0;i<sizeof(float)*84*8400;i+=31) digest=(digest^data[i])*1099511628211ULL;
  printf("FREQ_DONE iter=%u hash=%016llx\n",iteration,(unsigned long long)digest);
  return digest;
 }
 void prepare_input() {
  {
   auto map=hrt::map(input,map_write).expect("input map");
   auto *data=reinterpret_cast<unsigned char*>(map.buffer().data());
   for(size_t i=0;i<3*640*640;++i) data[i]=static_cast<unsigned char>((i*19+(i/640)*7)&255);
  }
  hrt::sync(input,sync_write_back,true).expect("input flush");
 }
};

static int apply_profile(int fd,int index) {
 _k_pm_domain_profile requested{.domain=PM_DOMAIN_KPU,.index=index};
 _k_pm_domain_profile current{.domain=PM_DOMAIN_KPU,.index=-1};
 int request=ioctl(fd,K_IOC_PM_SET_PROFILE,&requested);
 int readback=ioctl(fd,K_IOC_PM_GET_PROFILE,&current);
 printf("FREQ_PROFILE requested=%d actual=%d ret=%d/%d\n",index,current.index,request,readback);
 return request||readback||current.index!=index;
}
static double seconds() {
 timespec t{};
 clock_gettime(CLOCK_MONOTONIC,&t);
 return t.tv_sec+t.tv_nsec/1e9;
}

static void gray_trial(Network &model,GrayPanel &panel) {
 panel.show();
 const double start=seconds();
 puts("GRAY_PHASE before elapsed=0 load=0");
 GrayPanel::pause_ms(20000);
 const double on=seconds();
 printf("GRAY_PHASE active elapsed=%.3f load=1\n",on-start);
 unsigned count=0;
 do {
  if(model.measure(++count)!=0x6ccf4a675a6482c6ULL)
   throw std::runtime_error("gray output fingerprint mismatch");
 } while(seconds()-on<30);
 printf("GRAY_PHASE after elapsed=%.3f load=0 count=%u\n",seconds()-start,count);
 GrayPanel::pause_ms(20000);
 printf("GRAY_COMPLETE elapsed=%.3f count=%u\n",seconds()-start,count);
}

int main(int argc,char **argv) {
 setvbuf(stdout,nullptr,_IONBF,0);
 const bool gray=argc==3 && !strcmp(argv[2],"gray");
 if(argc!=2 && !gray) {puts("usage: frequency_probe.elf 200|400|800 or 200|400 gray");return 2;}
 const int profile=session_profile(argv[1]);
 if(profile<0 || (gray && profile==0))return 2;
 GrayPanel panel;
 constexpr int count=256;
 int fd=open("/dev/pm",O_RDWR);
 if(fd<0)return 3;
 _k_pm_domain_profile current{.domain=PM_DOMAIN_KPU,.index=-1};
 _k_pm_domain_governor gov{};
 gov.domain=PM_DOMAIN_KPU;
 if(ioctl(fd,K_IOC_PM_GET_PROFILE,&current)||current.index!=0||
    ioctl(fd,K_IOC_PM_GET_GOVERNOR,&gov)||gov.governor!=PM_GOVERNOR_MANUAL){close(fd);return 3;}
 int result=0;
 if(apply_profile(fd,profile))result=4;
 if(!result) try {
  if(gray) printf("FREQ_BEGIN profile=%d gray=1 no_camera=1\n",profile);
  else printf("FREQ_BEGIN profile=%d count=%d pace=0 no_camera=1 no_vo=1\n",profile,count);
  Network model;
  model.prepare_input();
  if(gray) gray_trial(model,panel);
  else {
  uint64_t expected=0;
  for(int i=1;i<=count;++i){
   printf("FREQ_LAUNCH iter=%d\n",i);
   uint64_t actual=model.measure(i);
   if(i==1)expected=actual;
   else if(actual!=expected)throw std::runtime_error("output fingerprint mismatch");
  }
  printf("FREQ_COMPLETE profile=%d count=%d hash=%016llx\n",profile,count,(unsigned long long)expected);
  }
 }catch(const std::exception &e){printf("FREQ_EXCEPTION %s\n",e.what());result=5;}
 if(gray && panel.close_panel())result=7;
 if(apply_profile(fd,0)) result=6;
 close(fd);
 printf("FREQ_END result=%d\n",result);
 return result;
}
