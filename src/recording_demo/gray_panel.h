#pragma once
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <time.h>
extern "C" {
#include "mpi_sys_api.h"
#include "mpi_vb_api.h"
#include "mpi_vo_api.h"
int demo_connector_start(void);
void demo_connector_close(int);
}

// Keep the same opaque frame pinned throughout all three phases.
class GrayPanel {
    static constexpr unsigned W=536, H=960, bytes=W*H*4;
    int connector=-1;
    bool vb=false, enabled=false;
    k_vb_blk_handle block=VB_INVALID_HANDLE;

    static void check(int ret, const char *step) {
        if(ret) throw std::runtime_error(step);
    }
public:
    void show() {
        static_assert(sizeof(k_video_frame_info)==224, "video ABI");
        kd_mpi_vo_disable();
        pause_ms(100);
        k_vb_config config{};
        config.max_pool_cnt=64;
        config.comm_pool[0].blk_cnt=2;
        config.comm_pool[0].blk_size=(bytes+1023)&~1023u;
        config.comm_pool[0].mode=VB_REMAP_MODE_NOCACHE;
        check(kd_mpi_vb_set_config(&config),"VB config");
        check(kd_mpi_vb_init(),"VB init");
        vb=true;
        connector=demo_connector_start();
        if(connector<0) throw std::runtime_error("connector");
        block=kd_mpi_vb_get_block(VB_INVALID_POOLID,bytes,nullptr);
        if(block==VB_INVALID_HANDLE) throw std::runtime_error("VB block");
        auto phys=kd_mpi_vb_handle_to_phyaddr(block);
        if(!phys) throw std::runtime_error("VB address");
        auto *pixels=static_cast<uint32_t*>(kd_mpi_sys_mmap(phys,bytes));
        if(!pixels || pixels==(void*)-1) throw std::runtime_error("OSD map");
        for(unsigned i=0;i<W*H;i++) pixels[i]=0xff808080u;
        check(kd_mpi_sys_munmap(pixels,bytes),"OSD unmap");
        k_vo_video_osd_attr attr{};
        attr.img_size.width=W; attr.img_size.height=H;
        attr.pixel_format=PIXEL_FORMAT_ARGB_8888;
        attr.stride=W*4/8; attr.global_alptha=255;
        check(kd_mpi_vo_set_video_osd_attr(K_VO_OSD0,&attr),"OSD attrs");
        k_video_frame_info frame{};
        frame.mod_id=K_ID_VO;
        frame.pool_id=kd_mpi_vb_handle_to_pool_id(block);
        frame.v_frame.width=W; frame.v_frame.height=H;
        frame.v_frame.stride[0]=W;
        frame.v_frame.pixel_format=attr.pixel_format;
        frame.v_frame.phys_addr[0]=phys;
        check(kd_mpi_vo_osd_enable(K_VO_OSD0),"OSD enable");
        enabled=true;
        check(kd_mpi_vo_chn_insert_frame(K_VO_OSD0+3,&frame),"OSD submit");
        puts("GRAY_FRAME rgb=128 osd=1 no_camera=1");
    }

    static void pause_ms(int ms) {
        timespec t{ms/1000,(ms%1000)*1000000L};
        while(nanosleep(&t,&t) && errno==EINTR) {}
    }

    int close_panel() {
        int ret=0;
        if(enabled) ret|=kd_mpi_vo_osd_disable(K_VO_OSD0);
        if(connector>=0) {ret|=kd_mpi_vo_disable(); pause_ms(250);}
        if(block!=VB_INVALID_HANDLE) {
            int refs=kd_mpi_vb_inquire_user_cnt(block);
            printf("GRAY_REFS count=%d\n",refs);
            if(refs==1) ret|=kd_mpi_vb_release_block(block);
            else ret=-1;
        }
        if(vb) ret|=kd_mpi_vb_exit();
        if(connector>=0) demo_connector_close(connector);
        printf("GRAY_CLOSE ret=%d\n",ret);
        return ret;
    }
};
