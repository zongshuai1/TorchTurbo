#include <array>
#include <algorithm>
#include <cstdint>
#include <torch_npu/csrc/framework/OpCommand.h>
extern "C" int launch_edges(void*,uint8_t**,int,int);
extern "C" int cp_edges(void *stream,uint8_t **ptrs,int len,int n) {
    if(!stream || !ptrs || len<n || n<1 || n>3) return -1;
    std::array<uint8_t*,10> data;
    std::copy_n(ptrs,10,data.begin());
    for(auto ptr : data) if(!ptr) return -2;
    try {
        at_npu::native::OpCommand::RunOpApiV2("CpQkvEdges",[=]() mutable -> int {
            return launch_edges(stream,data.data(),len,n);
        },false);
    } catch (...) {return -3;}
    return 0;
}
