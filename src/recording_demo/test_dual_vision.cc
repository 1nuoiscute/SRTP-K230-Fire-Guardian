// Linux host driver. One timestamp + one raw tensor per request, flush after rename.
#include "dual_vision.h"
#include <array>
#include <cassert>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <string>

using Shape = std::vector<unsigned>;
static void tests() {
    for (bool native: {false,true}) {
        unsigned n=native?5040:8400, c=native?4:7;
        Shape in{1,3,native?384u:640u,640}, out{1,native?5u:84u,n};
        auto model=fire::Model::identify(in,out,true,true);
        for (unsigned i=0; i<4; ++i) {
            auto bad=in;
            if (i==0) bad[2]=native?640:384;
            if (i==1) bad.pop_back();
            try { fire::Model::identify(bad,out,i!=2,i!=3); assert(false); }
            catch (const std::invalid_argument &) {}
        }
        std::vector<float> raw(model.floats());
        try { model.decode(raw.data(),raw.size()-1); assert(false); }
        catch (const std::invalid_argument &) {}
        for (unsigned i=0; i<301; ++i) {
            raw[i]=i==300 ? 300 : 40;
            raw[n+i]=40; raw[2*n+i]=40; raw[3*n+i]=40; raw[c*n+i]=.25f;
        }
        // All ties: candidate 301 is distinct but must never reach NMS.
        assert(model.decode(raw.data(),raw.size()).size()==1);
        assert(model.decode(raw.data(),raw.size(),fire::vi1,.3f).empty());
        raw[1]=50; // IoU exactly 0.6 survives.
        assert(model.decode(raw.data(),raw.size()).size()==2);
        for (unsigned i=0; i<301; ++i) {
            raw[i]=1+2*i; raw[2*n+i]=1;
        }
        auto boxes=model.decode(raw.data(),raw.size());
        assert(boxes.size()==100 && boxes[99].x1==397);
        auto v=fire::packet(1,1,0,"0123456789abcdef",boxes);
        assert(v.box_count==100 && v.boxes[11].score==250000);
    }
}

int main(int argc,char **argv) {
    if (argc==1) { tests(); return 0; }
    if (argc!=13 || strlen(argv[12])!=16) return 2;
    Shape dims;
    for (int i=1; i<=11; ++i) dims.push_back(std::stoul(argv[i]));
    auto model=fire::Model::identify(Shape(dims.begin(),dims.begin()+4),
                                    Shape(dims.begin()+4,dims.begin()+7),true,true);
    fire::Geometry g{dims[7],dims[8],dims[9],dims[10]};
    char prefix[17]{};
    memcpy(prefix,argv[12],16);
    std::vector<float> raw(model.floats());
    uint64_t ms,seq=0;
    std::cout<<std::setprecision(9);
    while (std::cin.read(reinterpret_cast<char*>(&ms),sizeof ms)) {
        if (!std::cin.read(reinterpret_cast<char*>(raw.data()),raw.size()*sizeof(float))) return 3;
        auto boxes=model.decode(raw.data(),raw.size(),g);
        auto v=fire::packet(1,++seq,ms,prefix,boxes,g);
        if (srtp_vis2_publish("vision.v2",&v)) return 4;
        std::cout<<boxes.size();
        for (const auto &b:boxes)
            std::cout<<' '<<b.x1<<' '<<b.y1<<' '<<b.x2<<' '<<b.y2<<' '<<b.score;
        std::cout<<std::endl;
    }
    return std::cin.gcount()!=0;
}
