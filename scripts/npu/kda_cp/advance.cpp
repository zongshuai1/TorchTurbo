#include <array>
#include <algorithm>
#include <cstdint>
#include <torch_npu/csrc/framework/OpCommand.h>
extern "C" int launch_cp_advance(void*,uint8_t**,int,int,int);
extern "C" int cp_advance(void *stream,uint8_t **ptrs,int len,int n,int gate) {
    if(!stream || !ptrs || len<n || n<1 || n>4096 || (gate!=4 && gate!=2)) return -1;
    std::array<uint8_t*,10> data;
    std::copy_n(ptrs,10,data.begin());
    for(auto ptr : data) if(!ptr) return -2;
    try {
        at_npu::native::OpCommand::RunOpApiV2("CpAdvanceH",[=]() mutable -> int {
            return launch_cp_advance(stream,data.data(),len,n,gate);
        },false);
    } catch (...) {return -3;}
    return 0;
}
