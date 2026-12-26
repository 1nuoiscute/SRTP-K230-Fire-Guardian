// Linux host. Only the nncase mapping and device calls are substituted.
#include <vector>
#include <chrono>
#include <cassert>
#include <random>
#include <filesystem>
#include <fstream>
#include <thread>
#include <cmath>
constexpr unsigned SW=1280, SH=720, RGB_BYTES=3*SW*SH;
constexpr char DIR[]=".";
double seconds(){ return 1.; }
enum { dt_uint8, dt_float32, map_write, map_read, sync_write_back, sync_invalidate };
using Shape=std::vector<unsigned>;
struct Result { Result expect(const char*) {return *this;} };
struct runtime_tensor {
    std::vector<float> storage;
    float* data(){return storage.data();}
    runtime_tensor& expect(const char*) {return *this;}
    runtime_tensor& buffer(){return *this;}
    size_t size(){return storage.size()*sizeof(float);}
};
namespace hrt {
constexpr int pool_shared=0;
runtime_tensor create(int type,Shape s,int){
    size_t n=type==dt_uint8?1:4;
    for(auto k:s)n*=k;
    return {std::vector<float>(n/4)};
}
runtime_tensor& map(runtime_tensor& t,int){return t;}
Result sync(runtime_tensor&,int,bool){return {};}
}
bool native;
struct interpreter {
    struct Desc {int datatype;};
    Result load_model(std::ifstream&){return {};}
    int inputs_size(){return 1;}
    int outputs_size(){return 1;}
    Shape input_shape(int){return {1,3,native?384u:640u,640};}
    Shape output_shape(int){return native?Shape{1,5,5040}:Shape{1,84,8400};}
    Desc input_desc(int){return {dt_uint8};}
    Desc output_desc(int){return {dt_float32};}
    Result input_tensor(int,runtime_tensor&){return {};}
    Result output_tensor(int,runtime_tensor&){return {};}
    Result run(){return {};}
};
#include "single_owner_fire.h"
template<class F> void rejects(F f){
    try {f(); assert(false);} catch(const std::invalid_argument&){}
}
int main(){
    namespace fs=std::filesystem;
    assert(fs::create_directory("owner-test"));
    fs::current_path("owner-test");
    std::ofstream("last640.kmodel")<<"fixture";
    std::ofstream("last640.kmodel.sha256")<<std::string(64,'a');
    std::mt19937 rng(9);
    for(bool flag:{false,true}){
        native=flag;
        Network net;
        std::vector<unsigned char> rgb(RGB_BYTES);
        assert(net.infer(rgb.data()).empty());
        rejects([&]{net.infer(nullptr);});
        interpreter api;
        auto m=fire::Model::identify(api.input_shape(0),api.output_shape(0),true,true);
        unsigned n=native?5040:8400, c=native?4:7;
        std::vector<float> a(m.floats());
        rejects([&]{m.decode(nullptr,0);});
        rejects([&]{m.decode(a.data(),0);});
        rejects([&]{m.decode(a.data(),a.size(),{});});
        rejects([&]{m.preprocess(rgb.data(),0,rgb.data(),0);});
        for(unsigned i=0;i<1000;i++){
            for(unsigned j=0;j<4;j++)a[j*n+i]=40;
            a[c*n+i]=.99f;
        }
        assert(m.decode(a.data(),a.size()).size()==1);
        for(float bad:{NAN,INFINITY,-INFINITY,-1.f,0.f,1e9f}){
            std::fill(a.begin(),a.end(),0);
            a[c*n]=.9f; a[0]=a[n]=40; a[2*n]=a[3*n]=bad;
            auto boxes=m.decode(a.data(),a.size());
            assert(boxes.size()==size_t(bad==1e9f));
            a[2*n]=a[3*n]=10; a[0]=bad;
            if(!std::isfinite(bad)||bad>640) assert(m.decode(a.data(),a.size()).empty());
        }
        for(int iter=0;iter<100;iter++){
            for(unsigned i=0;i<1000;i++){
                for(unsigned j=0;j<4;j++){
                    uint32_t bits=rng();
                    memcpy(&a[j*n+i],&bits,4);
                }
                a[c*n+i]=.8f;
            }
            for(auto b:m.decode(a.data(),a.size()))
                assert(0<=b.x1 && b.x1<b.x2 && b.x2<=SW && 0<=b.y1 && b.y1<b.y2 && b.y2<=SH);
        }
        auto v=fire::packet(1,1,0,"aaaaaaaaaaaaaaaa",{});
        std::string big(520,'x');
        for(auto path:{"","missing/file",big.c_str()}) assert(srtp_vis2_publish(path,&v));
        std::ofstream("file.next")<<"stale";
        assert(srtp_vis2_publish("file",&v));
        assert(!srtp_vis2_publish("ok",&v));
        VisWriter writer;
        for(int i=0;i<20;i++)writer.submit(1+i*.2,{});
    }
}
