#include "native_checkpoint.h"
#include <charconv>
#include <iostream>
#include <stdexcept>
#include <string_view>

int main(int argc,char** argv) try {
  if (argc!=4) throw std::runtime_error("usage: inkling-run inspect|load CHECKPOINT CAPACITY");
  std::string_view mode=argv[1], arg=argv[3];
  if (mode!="inspect" && mode!="load") throw std::runtime_error("invalid mode");
  int capacity=0;
  auto [end,ec]=std::from_chars(arg.data(),arg.data()+arg.size(),capacity);
  if(ec!=std::errc{} || end!=arg.data()+arg.size()) throw std::runtime_error("invalid capacity");
  inkling::Plan plan(capacity);
  inkling::Checkpoint model(argv[2]);
  std::cout<<"tensors="<<model.tensors.size()<<" weight_bytes="<<model.weight_bytes
           <<" visits="<<plan.visits.size()<<" int8_kv_bytes="<<plan.cache_bytes
           <<" conv_bytes="<<plan.conv_bytes<<" bank_bytes="<<plan.bank_bytes
           <<" workspace_bytes="<<plan.work_bytes<<" desktop_reserve_bytes="<<plan.desktop_reserve<<'\n';
  if(mode=="load") {
    inkling::Resident session(model,plan);
    std::cout<<"free_before="<<session.free_before<<" free_after_weights="<<session.free_after_weights
             <<" free_after_state="<<session.free_after_state<<'\n';
  }
  return 0;
} catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
