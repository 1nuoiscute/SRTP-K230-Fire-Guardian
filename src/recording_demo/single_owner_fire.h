#pragma once
// Include after DIR, RGB_BYTES, SW/SH and seconds() in the single-owner translation unit.
#include "dual_vision.h"
#include <mutex>
#include <condition_variable>
#include <stdexcept>
#include <fstream>
#include <thread>
#include <string>

static_assert(SW==1280 && SH==720 && RGB_BYTES==3*1280*720, "VI1 planar layout");
using Box = fire::Box;
class Network {
 interpreter net;
 runtime_tensor input,output;
 fire::Model load() {
    std::ifstream f(std::string(DIR)+"/last640.kmodel",std::ios::binary);
    if(!f) throw std::runtime_error("model missing");
    net.load_model(f).expect("model load");
    if(net.inputs_size()!=1 || net.outputs_size()!=1) throw std::runtime_error("model IO count");
    return fire::Model::identify(net.input_shape(0),net.output_shape(0),
        net.input_desc(0).datatype==dt_uint8,net.output_desc(0).datatype==dt_float32);
 }
 fire::Model model;
public:
 Network():model(load()) {
    input=hrt::create(dt_uint8,net.input_shape(0),hrt::pool_shared).expect("input alloc");
    output=hrt::create(dt_float32,net.output_shape(0),hrt::pool_shared).expect("output alloc");
    net.input_tensor(0,input).expect("input bind");
    net.output_tensor(0,output).expect("output bind");
    printf("SINGLE_MODEL_READY %s input_bytes=%zu output_bytes=%zu\n",
           model.name(),model.input_bytes(),model.floats()*sizeof(float));
 }
 std::vector<Box> infer(const unsigned char *rgb) {
    {
        auto map=hrt::map(input,map_write).expect("input map");
        model.preprocess(rgb,RGB_BYTES,reinterpret_cast<unsigned char*>(map.buffer().data()),map.buffer().size());
    }
    hrt::sync(input,sync_write_back,true).expect("input flush");
    net.run().expect("inference");
    hrt::sync(output,sync_invalidate,true).expect("output invalidate");
    auto map=hrt::map(output,map_read).expect("output map");
    if(map.buffer().size()<model.floats()*sizeof(float)) throw std::runtime_error("short output");
    return model.decode(reinterpret_cast<const float*>(map.buffer().data()),model.floats());
 }
};

// Only the worker touches sharefs after startup. A slow write replaces pending work with the latest frame.
class VisWriter {
    std::mutex lock;
    std::condition_variable ready;
    SrtpVisionV2 latest{};
    bool pending=false,stop=false;
    char prefix[17]{};
    uint64_t session=uint64_t(seconds()*1000000)+1,seq=0;
    double next=0;
    std::thread worker;
    void run() {
        for(;;) {
            std::unique_lock<std::mutex> guard(lock);
            ready.wait(guard,[this]{return pending || stop;});
            if(!pending) return;
            auto record=latest;
            pending=false;
            guard.unlock();
#ifdef SRTP_HOST_TEST
            if(srtp_vis2_publish("vision.v2",&record))
#else
            if(srtp_vis2_publish("/sharefs/srtp_clean/ui_overlay/status_ram/vision.v2",&record))
#endif
                perror("VIS2 publish");
        }
    }
public:
    VisWriter() {
        std::ifstream sidecar(std::string(DIR)+"/last640.kmodel.sha256");
        std::string digest;
        if(!(sidecar>>digest) || digest.size()!=64 ||
           digest.find_first_not_of("0123456789abcdef")!=std::string::npos) {
            puts("VIS2 disabled: missing or invalid KModel SHA256 sidecar");
            return;
        }
        memcpy(prefix,digest.data(),16);
        worker=std::thread(&VisWriter::run,this);
    }
    void submit(double begun,const std::vector<Box> &boxes) {
        if(!worker.joinable() || begun<next) return;
        if(next==0) next=begun;
        do { next+=1.0/6; } while(next<=begun);
        SrtpVisionV2 record{};
        try {
            record=fire::packet(session,++seq,uint64_t(begun*1000),prefix,boxes);
        } catch(const std::invalid_argument &) {
            puts("VIS2 invalid packet");
            return;
        }
        {
            std::lock_guard<std::mutex> guard(lock);
            latest=record;
            pending=true;
        }
        ready.notify_one();
    }
    ~VisWriter() {
        if(!worker.joinable()) return;
        {
            std::lock_guard<std::mutex> guard(lock);
            stop=true;
        }
        ready.notify_one();
        worker.join();
    }
};
