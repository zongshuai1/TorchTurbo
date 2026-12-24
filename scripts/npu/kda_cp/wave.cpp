#include <array>
#include <algorithm>
#include <functional>
#include <string>
#include <cstdint>
#include <acl/acl_rt.h>
#include <torch_npu/csrc/framework/OpCommand.h>

extern "C" void launch_cp_dhu(void*,uint8_t**,int,int,int,int,float,int);
using at_npu::native::OpCommand;

extern "C" int kcp_dhu(void* stream,uint8_t** ptrs,int tokens,int n,int chunks,int gate,float scale,int cores) {
    if(!stream || !ptrs || tokens<n || n<1 || chunks<n || (gate!=4 && gate!=2) ||
       cores<8 || cores>24 || cores>n*8) return -1;
    std::array<uint8_t*,12> data;
    std::copy_n(ptrs,12,data.begin());
    for(int i=0;i<12;i++) if(i!=6 && i!=9 && data[i]==nullptr) return -2;
    try {
        OpCommand::RunOpApiV2((ptrs[6] ? "KcpDhuDependent" : "KcpDhuIndependent"),[=]() mutable -> int {
            launch_cp_dhu(stream,data.data(),tokens,n,chunks,gate,scale,cores);
            return 0;
        },false);
    } catch(...) {return -3;}
    return 0;
}

static constexpr uint64_t complete=(16ULL<<32)|16ULL;
// Probe separately on already complete data before any queue use.
extern "C" int kcp_probe(void* stream,void* ptr) {
    return aclrtValueWait(ptr,complete,ACL_STREAM_WAIT_VALUE_EQ,stream);
}
extern "C" int kcp_wait(void* stream,void* ptr) {
    if(!stream || !ptr) return -1;
    try {
        OpCommand::RunOpApiV2("KcpDhuReady",[=]() -> int {
            return aclrtValueWait(ptr,complete,ACL_STREAM_WAIT_VALUE_EQ,stream);
        },false);
    } catch(...) {return -2;}
    return 0;
}
