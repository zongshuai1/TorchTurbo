#include <array>
#include <algorithm>
#include <cstdint>
#include <torch_npu/csrc/framework/OpCommand.h>
extern "C" int launch_final(void*,uint8_t**,int,int,int,float,float);
extern "C" int cp_final_enqueue(void *s,uint8_t **ptrs,int len,int chunks,int stage,float scale,float lower) {
    if(!s || !ptrs || len<=0 || chunks<1 || stage<2 || stage>12) return -1;
    std::array<uint8_t*,27> x;
    std::copy_n(ptrs,27,x.begin());
    for(auto p:x) if(!p) return -2;
    try {
        at_npu::native::OpCommand::RunOpApiV2("KcpFinalizeProfile",[=]() mutable -> int {
            return launch_final(s,x.data(),len,chunks,stage,scale,lower);
        },false);
    } catch (...) {return -4;}
    return 0;
}
