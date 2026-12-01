// Exercise the production host packet, paged graph and actual whole-layer miss
// handshake with the same rank-local MXF1 and native V2 inputs.
#include "common/cuda_check.hpp"
#include "kernels/expert_demand.hpp"
#include "kernels/glm_moe_launch.hpp"
#include "kernels/sm12x_moe.hpp"
#include <cuda.h>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <thread>

namespace {
using namespace dgpp;
using expert::PacketDirect;
using expert::PacketSource;
constexpr int E=384, H=5120, K=6;
using Bytes = std::vector<uint8_t>;
void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
template<class T> struct Device {
  T* p{};
  explicit Device(size_t n) { DGPP_CUDA_OK(cudaMalloc(&p,n*sizeof(T))); }
  ~Device() { cudaFree(p); }
  Device(const Device&) = delete;
};
template<class T> struct Mapped {
  T *host{}, *device{};
  explicit Mapped(size_t n) {
    DGPP_CUDA_OK(cudaHostAlloc(&host,n*sizeof(T),cudaHostAllocMapped));
    DGPP_CUDA_OK(cudaHostGetDevicePointer(&device,host,0));
  }
  ~Mapped() { cudaFreeHost(host); }
  Mapped(const Mapped&) = delete;
};
struct Stream {
  cudaStream_t s;
  Stream() { DGPP_CUDA_OK(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(s); }
};
Bytes read(const char* name) {
  std::ifstream f(name,std::ios::binary|std::ios::ate);
  auto n=f.tellg();
  check(n>0 && n<(16<<20),"fixture extent");
  Bytes bytes(static_cast<size_t>(n)); f.seekg(0);
  check(bool(f.read(reinterpret_cast<char*>(bytes.data()),n)),"fixture read");
  return bytes;
}
struct Record {
  size_t bytes;
  Device<uint8_t> native, flat;
  Mapped<uint8_t> mapped;
  Record(const Bytes& n,const Bytes& f) : bytes(f.size()),native(n.size()),flat(bytes),mapped(bytes) {
    mx_direct::validate_b12x_flat_record(f);
    check(n.size()==mx_direct::b12x_flat_layout(bytes).native_record_bytes,"V2 page");
    std::memcpy(mapped.host,f.data(),bytes);
    DGPP_CUDA_OK(cudaMemcpy(native.p,n.data(),n.size(),cudaMemcpyHostToDevice));
    DGPP_CUDA_OK(cudaMemcpy(flat.p,f.data(),bytes,cudaMemcpyHostToDevice));
  }
};
struct Capture {
  cudaGraph_t graph{};
  cudaGraphExec_t exec{};
  Capture(cudaStream_t s,auto emit,int regs,int shared) {
    DGPP_CUDA_OK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
    emit();
    DGPP_CUDA_OK(cudaStreamEndCapture(s,&graph));
    size_t count=0;
    DGPP_CUDA_OK(cudaGraphGetNodes(graph,nullptr,&count));
    check(count==3,"expected packet, b12x and fold graph nodes");
    std::array<cudaGraphNode_t,3> nodes;
    DGPP_CUDA_OK(cudaGraphGetNodes(graph,nodes.data(),&count));
    int matches=0;
    for (auto node : nodes) {
      CUDA_KERNEL_NODE_PARAMS params{};
      check(cuGraphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(node),&params)==CUDA_SUCCESS,"node params");
      CUfunction fn=params.func;
      if (!fn) check(cuKernelGetFunction(&fn,params.kern)==CUDA_SUCCESS,"kernel handle");
      const char* name{};
      check(cuFuncGetName(&name,fn)==CUDA_SUCCESS,"node symbol");
      if (!std::strstr(name,"W4A16FusedMoeKernel")) continue;
      int actual=0,local=0;
      check(cuFuncGetAttribute(&actual,CU_FUNC_ATTRIBUTE_NUM_REGS,fn)==CUDA_SUCCESS &&
            cuFuncGetAttribute(&local,CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,fn)==CUDA_SUCCESS &&
            actual==regs && local==0 && int(params.sharedMemBytes)==shared &&
            params.gridDimX==32 && params.blockDimX==256,"wrong compiled consumer");
      ++matches;
    }
    check(matches==1,"missing b12x graph node");
    DGPP_CUDA_OK(cudaGraphInstantiate(&exec,graph,0));
  }
  ~Capture() { cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); }
};
template<class T> std::vector<T> collect(const Device<T>& buf,size_t n) {
  std::vector<T> result(n);
  DGPP_CUDA_OK(cudaMemcpy(result.data(),buf.p,n*sizeof(T),cudaMemcpyDeviceToHost));
  return result;
}
using Records=std::vector<std::unique_ptr<Record>>;
void exercise(const Records& records,Sm12xMoe& native,Sm12xMoe& consumer,int n,bool special) {
  Stream graph, service;
  std::vector<int32_t> ids(n*K);
  for (int r=0;r<n;++r) for (int j=0;j<K;++j) ids[r*K+j]=j;
  std::vector<float> weights(n*K);
  for (int j=0;j<n*K;++j) weights[j]=float(1+j%K)/21;
  std::vector<uint16_t> inputs(n*H);
  for (int j=0;j<n*H;++j) inputs[j]=((j%3==0)<<15)|(0x3e80+(j*19)%256);
  Device<int32_t> dids(ids.size()); Device<float> scores(weights.size());
  Device<uint16_t> hidden(inputs.size()), fold(n*H);
  Device<uint32_t> slots(n*(K+1)*H);
  Device<uint64_t> table(6*E);
  Mapped<uint64_t> mirror(6*E); Mapped<ExpertDemand> mailbox(1);
  *mailbox.host={};
  std::vector<uint32_t> seed(n*(K+1)*H,0x7fc0babeu);
  for (int r=0;r<n;++r) std::fill_n(seed.data()+(r*(K+1)+K)*H,H,std::bit_cast<uint32_t>(.125f*(r+1)));
  DGPP_CUDA_OK(cudaMemcpy(dids.p,ids.data(),ids.size()*4,cudaMemcpyHostToDevice));
  DGPP_CUDA_OK(cudaMemcpy(scores.p,weights.data(),weights.size()*4,cudaMemcpyHostToDevice));
  DGPP_CUDA_OK(cudaMemcpy(hidden.p,inputs.data(),inputs.size()*2,cudaMemcpyHostToDevice));
  DGPP_CUDA_OK(cudaStreamSynchronize(nullptr));
  std::vector<const uint8_t*> native_views(E,records[0]->native.p);
  std::vector<PacketSource> resident(E,{records[0]->flat.p,records[0]->bytes});
  for (int e=0;e<K;++e) {
    const auto& rec=*records[e%records.size()];
    native_views[e]=rec.native.p; resident[e]={rec.flat.p,rec.bytes};
  }
  Device<uint8_t> moved(std::max(records[0]->bytes,records[1]->bytes));
  auto seed_slots=[&]{DGPP_CUDA_OK(cudaMemcpyAsync(slots.p,seed.data(),seed.size()*4,cudaMemcpyHostToDevice,graph.s));};
  auto sum=[&]{launch_moe_slot_accum(fold.p,reinterpret_cast<float*>(slots.p),scores.p,n,H,K,graph.s);};
  auto snap=[&]{
    DGPP_CUDA_OK(cudaStreamSynchronize(graph.s));
    return std::pair{collect(slots,seed.size()),collect(fold,n*H)};
  };
  auto reference=[&]{
    native.prepare(ids,native_views,n,graph.s); seed_slots();
    check(!native.run(hidden.p,dids.p,scores.p,reinterpret_cast<float*>(slots.p),n,graph.s),"stock dispatch");
    sum(); auto result=snap();
    for (auto b : result.first) check(std::isfinite(std::bit_cast<float>(b)),"unwritten native slot");
    return result;
  };
  auto expected=reference();
  auto publish=[&](cudaStream_t stream, bool evict) {
    for (int e=0;e<E;++e) {
      PacketSource src=e<K && !(evict && e==0) ? resident[e] : PacketSource{};
      auto w13=mirror.host+3*e, w2=mirror.host+3*(E+e);
      if (special) src.write_flat_b12x_binding(w13,w2,true);
      else src.write_binding(w13,w2,PacketDirect::kB12x,true);
    }
    DGPP_CUDA_OK(cudaMemcpyAsync(table.p,mirror.host,6*E*8,cudaMemcpyHostToDevice,stream));
  };
  auto kernel=[&](cudaStream_t stream,const uint64_t* bindings) {
    check(consumer.run(hidden.p,dids.p,scores.p,reinterpret_cast<float*>(slots.p),n,stream,bindings,
                       expert::ExpertProjection::kAll,nullptr,true)==special,"production dispatcher returned wrong reader");
  };
  publish(graph.s,false);
  DGPP_CUDA_OK(cudaStreamSynchronize(graph.s));
  Capture cap(graph.s,[&]{
    consumer.prepare_device(table.p,dids.p,mailbox.device,n,graph.s,false,true);
    kernel(graph.s,table.p); sum();
  }, special ? (n==24?135:112) : (n==24?214:190),special?68608:69632);
  auto replay=[&]{
    *mailbox.host={}; seed_slots(); DGPP_CUDA_OK(cudaGraphLaunch(cap.exec,graph.s));
  };
  replay(); check(snap()==expected && !mailbox.host->serviced,"resident graph slots/fold");
  auto cold=resident;
  cold[0]={records[0]->mapped.device, records[0]->bytes};
  consumer.prepare(ids,{},n,graph.s,{},cold); seed_slots(); kernel(graph.s,nullptr); sum();
  check(snap()==expected,"eager mapped slots/fold");
  publish(graph.s,true);
  replay();
  const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(10);
  try {
    while (__atomic_load_n(&mailbox.host->request,__ATOMIC_ACQUIRE)!=1) {
      check(std::chrono::steady_clock::now()<deadline,"missing graph miss notification");
      std::this_thread::yield();
    }
    check(std::equal(ids.begin(),ids.end(),mailbox.host->ids),"incorrect miss routes");
    consumer.prepare(ids,{},n,service.s,{},cold); kernel(service.s,nullptr);
    DGPP_CUDA_OK(cudaMemcpyAsync(moved.p,records[0]->mapped.host,records[0]->bytes,cudaMemcpyHostToDevice,service.s));
    resident[0]={moved.p,records[0]->bytes}; publish(service.s,false);
    DGPP_CUDA_OK(cudaStreamSynchronize(service.s));
    __atomic_store_n(&mailbox.host->request,2u,__ATOMIC_RELEASE);
  } catch (...) { __atomic_store_n(&mailbox.host->request,3u,__ATOMIC_RELEASE); throw; }
  check(snap()==expected && mailbox.host->serviced,"graph missed layer slots/fold");
  replay(); check(snap()==expected && !mailbox.host->serviced,"promoted graph hit");
  // Reuse the same physical base for another record and scale layout.
  DGPP_CUDA_OK(cudaMemcpyAsync(moved.p,records[1]->flat.p,records[1]->bytes,cudaMemcpyDeviceToDevice,graph.s));
  native_views[0]=records[1]->native.p; resident[0]={moved.p,records[1]->bytes};
  auto rebound=reference(); check(rebound!=expected,"real fixture rebind produced identical output");
  publish(graph.s,false); replay();
  check(snap()==rebound && !mailbox.host->serviced,"rebound graph slots/fold");
  std::printf("PRODUCTION_FLAT_DISPATCH_PASS reader=%s rows=%d regs=%d eager_mapped=1 graph_hit=1 graph_miss=1 promoted=1 rebound=1 slots_fold_exact=1\n",
              special?"prebound":"generic",n,special?(n==24?135:112):(n==24?214:190));
}
}

int main(int argc,char** argv) try {
  check(argc>=6 && argc%2==0,"expected --prebound|--generic and at least two native/flat pairs");
  const bool special=std::string_view(argv[1])=="--prebound";
  check(special || std::string_view(argv[1])=="--generic","bad reader");
  setenv("DGPP_MX_PACKET_FLAT_PREBOUND",special?"1":"0",1);
  setenv("DGPP_MX_ROUTE_TILES","paired",1);
  setenv("DGPP_B12X_SIX_ROW_BLOCKS","32",1);
  int devices{};
  if (cudaGetDeviceCount(&devices)!=cudaSuccess || !devices) return 2;
  Records records;
  for (int i=2;i<argc;i+=2) records.push_back(std::make_unique<Record>(read(argv[i]),read(argv[i+1])));
  check(records[0]->bytes!=records[1]->bytes,"first two records must have different exact lengths");
  Sm12xMoe native(32,true), consumer(32,true,PacketDirect::kB12x);
  for (int n : {1,4,6,24}) exercise(records,native,consumer,n,special);
  return 0;
} catch (const std::exception& e) { std::fprintf(stderr,"FAIL %s\n",e.what()); return 1; }
