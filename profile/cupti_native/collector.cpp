// External CUDA injection collector, built against the CUDA 13 CUPTI SDK.
// Buffer callbacks only transfer ownership of preallocated storage. In particular,
// neither callback calls CUPTI, allocates, parses records, or performs disk I/O.
#include <cupti.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <stdexcept>
#include <thread>
#include <vector>
#include <unistd.h>
#include <time.h>

namespace {
thread_local std::vector<uint64_t> external_stack;
struct Buffer { uint8_t* data = nullptr; size_t valid = 0; };
struct Collector {
  pid_t pid = getpid();
  std::string directory, error;
  size_t buffer_size = 0;
  unsigned flush_ms = 100;
  bool layers = false, provenance = false, graph_subscribed = false;
  CUpti_SubscriberHandle graph_subscriber{};
  FILE* graph_nodes = nullptr;
  std::mutex graph_mutex;
  std::vector<Buffer> buffers;
  // Fixed-capacity rings; each buffer is free, owned by CUPTI, ready, or parsing.
  std::vector<size_t> free_ring, ready_ring;
  size_t free_head = 0, free_count = 0, ready_head = 0, ready_count = 0;
  std::mutex queue_mutex, error_mutex, control_mutex;
  std::condition_variable ready_cv, control_cv;
  std::atomic<bool> stop_control{false}, stop_worker{false}, initialized{false};
  std::atomic<uint64_t> starvation{0}, parse_errors{0}, dropped{0};
  uint64_t records = 0, counts[6] = {};
  uint32_t version = 0;
  FILE* events = nullptr;
  FILE* markers = nullptr;
  std::thread worker, control;
  std::vector<CUpti_ActivityKind> enabled;

  void fail(const std::string& message) {
    std::lock_guard<std::mutex> lock(error_mutex);
    if (error.empty()) error = message;
  }
  bool check(CUptiResult result, const char* operation) {
    if (result == CUPTI_SUCCESS) return true;
    const char* name = nullptr;
    cuptiGetResultString(result, &name);
    fail(std::string(operation) + ": " + (name ? name : "unknown CUPTI error"));
    return false;
  }
  static std::string quote(const char* value) {
    std::string result = "\"";
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(value ? value : ""); *p; ++p) {
      if (*p == '"' || *p == '\\') { result += '\\'; result += static_cast<char>(*p); }
      else if (*p < 32) { char escape[7]; std::snprintf(escape, sizeof escape, "\\u%04x", *p); result += escape; }
      else result += static_cast<char>(*p);
    }
    return result + '"';
  }
  void status(bool finished) {
    std::string path = directory + "/status-" + std::to_string(pid) + ".json";
    std::string temporary = path + ".tmp";
    FILE* output = std::fopen(temporary.c_str(), "w");
    if (!output) { fail("cannot open status output"); return; }
    std::string message;
    { std::lock_guard<std::mutex> lock(error_mutex); message = error; }
    std::fprintf(output,
      "{\"initialized\":%s,\"cupti_version\":%u,\"records_written\":%llu,"
      "\"dropped_records\":%llu,\"buffer_starvation\":%llu,\"parse_errors\":%llu,"
      "\"error\":%s,\"finished\":%s,\"pid\":%d,\"counts\":{"
      "\"kernel\":%llu,\"memcpy\":%llu,\"memset\":%llu,\"driver\":%llu,\"synchronization\":%llu,\"runtime\":%llu}}\n",
      initialized ? "true" : "false", version, (unsigned long long)records,
      (unsigned long long)dropped.load(), (unsigned long long)starvation.load(),
      (unsigned long long)parse_errors.load(), quote(message.c_str()).c_str(), finished ? "true" : "false", pid,
      (unsigned long long)counts[0], (unsigned long long)counts[1], (unsigned long long)counts[2],
      (unsigned long long)counts[3], (unsigned long long)counts[4], (unsigned long long)counts[5]);
    bool bad = std::ferror(output);
    if (std::fclose(output) != 0) bad = true;
    if (bad || std::rename(temporary.c_str(), path.c_str()) != 0) fail("cannot write status output");
  }
  void marker(const std::string& fields) {
    std::string line = fields + ",\"pid\":" + std::to_string(pid) + "}\n";
    if (std::fwrite(line.data(), 1, line.size(), markers) != line.size()) fail("cannot write markers output");
  }
  void calibrate_clock() {
    // Bracket CUPTI's host clock with wall time. This never synchronizes CUDA.
    // The midpoint and half-width express the clock mapping and its uncertainty.
    timespec before{}, after{}; uint64_t timestamp = 0;
    if (clock_gettime(CLOCK_REALTIME, &before) != 0) { fail("cannot read realtime clock"); return; }
    if (!check(cuptiGetTimestamp(&timestamp), "calibrate clock")) return;
    if (clock_gettime(CLOCK_REALTIME, &after) != 0) { fail("cannot read realtime clock"); return; }
    uint64_t first = uint64_t(before.tv_sec) * 1000000000ULL + before.tv_nsec;
    uint64_t last = uint64_t(after.tv_sec) * 1000000000ULL + after.tv_nsec;
    if (last < first) { fail("realtime clock moved backwards during calibration"); return; }
    marker("{\"kind\":\"clock\",\"cupti_ns\":" + std::to_string(timestamp) +
      ",\"realtime_ns\":" + std::to_string(first + (last - first) / 2) +
      ",\"uncertainty_ns\":" + std::to_string((last - first + 1) / 2));
  }
  void emit(CUpti_Activity* record) {
    const char* kind = nullptr; const char* name = nullptr;
    uint64_t start = 0, end = 0, bytes = 0;
    uint32_t device = 0, context = 0, stream = 0, correlation = 0, tid = 0;
    unsigned index = 0, copy_kind = 0; bool gpu = true;
    std::string fallback, extra;
    switch (record->kind) {
      case CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION: {
        auto* r = reinterpret_cast<CUpti_ActivityExternalCorrelation*>(record);
        if (r->externalKind == CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0)
          marker("{\"kind\":\"external\",\"correlation\":" + std::to_string(r->correlationId) +
            ",\"external_id\":" + std::to_string(r->externalId));
        return;
      }
      case CUPTI_ACTIVITY_KIND_CUDA_EVENT: {
        auto* r = reinterpret_cast<CUpti_ActivityCudaEvent2*>(record);
        marker("{\"kind\":\"cuda_event\",\"correlation\":" + std::to_string(r->correlationId) +
          ",\"device\":" + std::to_string(r->deviceId) + ",\"context\":" + std::to_string(r->contextId) +
          ",\"stream\":" + std::to_string(r->streamId) + ",\"timestamp_ns\":" + std::to_string(r->deviceTimestamp) +
          ",\"event_id\":" + std::to_string(r->eventId) + ",\"sync_id\":" + std::to_string(r->cudaEventSyncId));
        return;
      }
      case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: {
        auto* r = reinterpret_cast<CUpti_ActivityKernel10*>(record);
        kind = "kernel"; name = r->name; start = r->start; end = r->end;
        extra = ",\"graph_id\":" + std::to_string(r->graphId) +
          ",\"graph_node_id\":" + std::to_string(r->graphNodeId) +
          ",\"grid\":[" + std::to_string(r->gridX) + "," + std::to_string(r->gridY) + "," + std::to_string(r->gridZ) + "]" +
          ",\"block\":[" + std::to_string(r->blockX) + "," + std::to_string(r->blockY) + "," + std::to_string(r->blockZ) + "]" +
          ",\"registers_per_thread\":" + std::to_string(r->registersPerThread) +
          ",\"static_shared_bytes\":" + std::to_string(r->staticSharedMemory) +
          ",\"dynamic_shared_bytes\":" + std::to_string(r->dynamicSharedMemory);
        device = r->deviceId; context = r->contextId; stream = r->streamId; correlation = r->correlationId; break;
      }
      case CUPTI_ACTIVITY_KIND_MEMCPY: {
        auto* r = reinterpret_cast<CUpti_ActivityMemcpy6*>(record);
        kind = "memcpy"; name = "memcpy"; index = 1; start = r->start; end = r->end;
        device = r->deviceId; context = r->contextId; stream = r->streamId; correlation = r->correlationId;
        bytes = r->bytes; copy_kind = r->copyKind; break;
      }
      case CUPTI_ACTIVITY_KIND_MEMSET: {
        auto* r = reinterpret_cast<CUpti_ActivityMemset4*>(record);
        kind = "memset"; name = "memset"; index = 2; start = r->start; end = r->end;
        device = r->deviceId; context = r->contextId; stream = r->streamId; correlation = r->correlationId; bytes = r->bytes; break;
      }
      case CUPTI_ACTIVITY_KIND_DRIVER:
      case CUPTI_ACTIVITY_KIND_RUNTIME: {
        auto* r = reinterpret_cast<CUpti_ActivityAPI*>(record);
        bool runtime = record->kind == CUPTI_ACTIVITY_KIND_RUNTIME;
        kind = runtime ? "runtime" : "driver"; index = runtime ? 5 : 3;
        gpu = false; start = r->start; end = r->end;
        correlation = r->correlationId; tid = r->threadId;
        auto domain = runtime ? CUPTI_CB_DOMAIN_RUNTIME_API : CUPTI_CB_DOMAIN_DRIVER_API;
        if (cuptiGetCallbackName(domain, r->cbid, &name) != CUPTI_SUCCESS || !name) {
          fallback = std::string(kind) + "_" + std::to_string(r->cbid); name = fallback.c_str();
        }
        break;
      }
      case CUPTI_ACTIVITY_KIND_SYNCHRONIZATION: {
        auto* r = reinterpret_cast<CUpti_ActivitySynchronization2*>(record);
        kind = "synchronization"; index = 4; start = r->start; end = r->end;
        context = r->contextId; stream = r->streamId; correlation = r->correlationId;
        fallback = "synchronization_" + std::to_string(r->type); name = fallback.c_str(); break;
      }
      default: return;
    }
    // Forced flush can return incomplete records. Explicitly flag missing timings.
    if (start == 0 || end < start || end == 0) { ++parse_errors; return; }
    std::string line = "{\"kind\":" + quote(kind) + ",\"name\":" + quote(name) +
      ",\"start_ns\":" + std::to_string(start) + ",\"end_ns\":" + std::to_string(end) +
      ",\"pid\":" + std::to_string(pid) + ",\"correlation\":" + std::to_string(correlation);
    if (gpu) {
      line += ",\"context\":" + std::to_string(context) + ",\"stream\":" + std::to_string(stream);
      // Synchronization records do not carry a device ID in CUPTI.
      if (index != 4) line += ",\"device\":" + std::to_string(device);
    } else line += ",\"tid\":" + std::to_string(tid);
    if (index == 1 || index == 2) line += ",\"bytes\":" + std::to_string(bytes);
    if (index == 1) line += ",\"copy_kind\":" + std::to_string(copy_kind);
    line += extra + "}\n";
    if (std::fwrite(line.data(), 1, line.size(), events) != line.size()) fail("cannot write events output");
    else { ++records; ++counts[index]; }
  }
  void parse(size_t index) {
    auto& buffer = buffers[index]; CUpti_Activity* record = nullptr;
    while (true) {
      CUptiResult result = cuptiActivityGetNextRecord(buffer.data, buffer.valid, &record);
      if (result == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
      if (result != CUPTI_SUCCESS) { ++parse_errors; check(result, "parse activity"); break; }
      emit(record);
    }
    // CUDA 6+ buffers and the dropped-record counter are global, not per context.
    size_t lost = 0;
    if (check(cuptiActivityGetNumDroppedRecords(nullptr, 0, &lost), "query dropped records")) dropped += lost;
    { std::lock_guard<std::mutex> lock(queue_mutex);
      free_ring[(free_head + free_count) % buffers.size()] = index; ++free_count;
    }
  }
  void run_worker() {
    calibrate_clock();
    auto next_clock = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    auto next_status = std::chrono::steady_clock::now();
    while (true) {
      size_t index = 0; bool have = false;
      { std::unique_lock<std::mutex> lock(queue_mutex);
        ready_cv.wait_for(lock, std::chrono::milliseconds(flush_ms < 1000 ? flush_ms : 1000), [&] { return ready_count || stop_worker.load(); });
        if (ready_count) { index = ready_ring[ready_head]; ready_head = (ready_head + 1) % buffers.size(); --ready_count; have = true; }
        else if (stop_worker) break;
      }
      if (have) parse(index);
      if (std::chrono::steady_clock::now() >= next_clock) {
        calibrate_clock(); next_clock = std::chrono::steady_clock::now() + std::chrono::seconds(1);
      }
      if (std::chrono::steady_clock::now() >= next_status) {
        if (std::fflush(markers) != 0) fail("cannot flush markers output");
        if (std::fflush(events) != 0) fail("cannot flush events output");
        status(false); next_status = std::chrono::steady_clock::now() + std::chrono::milliseconds(flush_ms);
      }
    }
    size_t lost = 0;
    if (check(cuptiActivityGetNumDroppedRecords(nullptr, 0, &lost), "query final dropped records")) dropped += lost;
    calibrate_clock();
    if (std::fclose(markers) != 0) fail("cannot close markers output");
    markers = nullptr;
    if (std::fclose(events) != 0) fail("cannot close events output");
    events = nullptr; status(true);
  }
  void finish() {
    if (getpid() != pid) return; // A forked child must not touch inherited threads/locks.
    stop_control = true; control_cv.notify_one();
    // Resource callbacks own a separate diagnostic file. Unsubscribe before
    // closing it; on failure retain process-lifetime storage and report loss.
    bool graph_stopped = !graph_subscribed;
    if (graph_subscribed) {
      graph_stopped = check(cuptiUnsubscribe(graph_subscriber), "unsubscribe graph resources");
      if (graph_stopped) graph_subscribed = false;
    }
    { std::lock_guard<std::mutex> lock(graph_mutex);
      if (graph_nodes && graph_stopped) {
        if (std::fclose(graph_nodes) != 0) fail("cannot close graph node output");
        graph_nodes = nullptr;
      } else if (graph_nodes && std::fflush(graph_nodes) != 0) fail("cannot flush graph node output");
    }
    if (control.joinable()) control.join();
    // Flush without imposing any CUDA device synchronization. Keep callbacks and
    // their storage alive through process teardown; deliberately do not finalize CUPTI.
    check(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED), "final flush");
    for (auto kind : enabled) check(cuptiActivityDisable(kind), "disable activity");
    check(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED), "post-disable flush");
    stop_worker = true; ready_cv.notify_one();
    if (worker.joinable()) worker.join();
    else { if (events) { std::fclose(events); events = nullptr; }
      if (markers) { std::fclose(markers); markers = nullptr; } status(true); }
  }
};
Collector* collector = nullptr;

// These opt-in RESOURCE callbacks are distinct from the allocation-free activity
// buffer callbacks. Retain only exact node/source and clone edges, never order.
void CUPTIAPI graph_resource(void* userdata, CUpti_CallbackDomain domain,
                            CUpti_CallbackId cbid, const void* cbdata) {
  auto* c = static_cast<Collector*>(userdata);
  if (!c || getpid() != c->pid || domain != CUPTI_CB_DOMAIN_RESOURCE || !cbdata) return;
  if (cbid != CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED && cbid != CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED) return;
  const auto* resource = static_cast<const CUpti_ResourceData*>(cbdata);
  const auto* data = static_cast<const CUpti_GraphData*>(resource->resourceDescriptor);
  if (!data) { c->fail("missing graph resource descriptor"); return; }
  uint64_t node = 0, original = 0;
  if (!c->check(cuptiGetGraphNodeId(data->node, &node), "get graph node ID")) return;
  if (cbid == CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED &&
      !c->check(cuptiGetGraphNodeId(data->originalNode, &original), "get original graph node ID")) return;
  const uint64_t external = external_stack.empty() ? 0 : external_stack.back();
  if (cbid == CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED && !external) return;
  std::lock_guard<std::mutex> lock(c->graph_mutex);
  if (!c->graph_nodes) { c->fail("graph callback without output file"); return; }
  int written = cbid == CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED
    ? std::fprintf(c->graph_nodes, "{\"kind\":\"clone\",\"graph_node_id\":%llu,\"original_graph_node_id\":%llu,\"pid\":%d}\n",
        (unsigned long long)node, (unsigned long long)original, c->pid)
    : std::fprintf(c->graph_nodes, "{\"kind\":\"node\",\"graph_node_id\":%llu,\"external_id\":%llu,\"pid\":%d}\n",
        (unsigned long long)node, (unsigned long long)external, c->pid);
  if (written < 0 || std::fflush(c->graph_nodes) != 0) c->fail("cannot write graph node output");
}

void CUPTIAPI request_buffer(uint8_t** buffer, size_t* size, size_t* max_records) {
  *buffer = nullptr; *size = 0; *max_records = 0;
  Collector* c = collector;
  if (!c || getpid() != c->pid || c->stop_worker) return;
  std::lock_guard<std::mutex> lock(c->queue_mutex);
  if (!c->free_count) { ++c->starvation; return; }
  size_t index = c->free_ring[c->free_head];
  c->free_head = (c->free_head + 1) % c->buffers.size(); --c->free_count;
  *buffer = c->buffers[index].data; *size = c->buffer_size;
}
void CUPTIAPI complete_buffer(CUcontext, uint32_t, uint8_t* buffer, size_t, size_t valid) {
  Collector* c = collector;
  if (!c || getpid() != c->pid) return;
  { std::lock_guard<std::mutex> lock(c->queue_mutex);
    for (size_t index = 0; index < c->buffers.size(); ++index) {
      if (c->buffers[index].data == buffer) {
        c->buffers[index].valid = valid;
        c->ready_ring[(c->ready_head + c->ready_count) % c->buffers.size()] = index; ++c->ready_count; break;
      }
    }
  }
  c->ready_cv.notify_one();
}
void finish_capture() { if (collector) collector->finish(); }
size_t env_number(const char* key, size_t default_value, size_t minimum, size_t maximum) {
  const char* text = std::getenv(key);
  if (!text) return default_value;
  char* end = nullptr; unsigned long long value = std::strtoull(text, &end, 10);
  if (!*text || *end || value < minimum || value > maximum) throw std::runtime_error(std::string("invalid ") + key);
  return static_cast<size_t>(value);
}
} // namespace

extern "C" int InitializeInjection() {
  static std::once_flag once;
  static int result = 1;
  std::call_once(once, [] {
    const char* target = std::getenv("DL_ALCHEMY_CUPTI_TARGET_PID");
    if (target && std::string(target) != std::to_string(getpid())) return;
    const char* directory = std::getenv("DL_ALCHEMY_CUPTI_DIR");
    if (!directory || !*directory) { result = 0; return; }
    // The state is intentionally process-lifetime: CUPTI may still own buffers
    // after forced flush, and its teardown may invoke registered callbacks.
    collector = new Collector(); Collector& c = *collector; c.directory = directory;
    try {
      const char* layers = std::getenv("DL_ALCHEMY_PROFILE_LAYERS");
      c.layers = layers && std::strcmp(layers, "1") == 0;
      const char* provenance = std::getenv("DL_ALCHEMY_PROFILE_PROVENANCE");
      c.provenance = provenance && std::strcmp(provenance, "1") == 0;
      std::filesystem::create_directories(c.directory);
      c.buffer_size = env_number("DL_ALCHEMY_CUPTI_BUFFER_MB", 2, 1, 256) * 1024 * 1024;
      size_t pool = env_number("DL_ALCHEMY_CUPTI_POOL_BUFFERS", 8, 1, 1024);
      if (pool > (size_t(1024) * 1024 * 1024) / c.buffer_size) throw std::runtime_error("buffer pool exceeds 1 GiB limit");
      c.flush_ms = env_number("DL_ALCHEMY_CUPTI_FLUSH_MS", 1000, 1, 60000);
      c.buffers.resize(pool); c.free_ring.resize(pool); c.ready_ring.resize(pool);
      for (size_t index = 0; index < pool; ++index) {
        void* memory = nullptr;
        if (posix_memalign(&memory, 64, c.buffer_size) != 0) throw std::runtime_error("buffer pool allocation failed");
        // Fault in pages before callbacks ever hand storage to CUPTI.
        std::memset(memory, 0, c.buffer_size);
        c.buffers[index].data = static_cast<uint8_t*>(memory); c.free_ring[index] = index;
      }
      c.free_count = pool;
      c.events = std::fopen((c.directory + "/events-" + std::to_string(c.pid) + ".jsonl").c_str(), "w");
      if (!c.events) throw std::runtime_error("cannot open events output");
      c.markers = std::fopen((c.directory + "/markers-" + std::to_string(c.pid) + ".jsonl").c_str(), "w");
      if (!c.markers) { std::fclose(c.events); c.events = nullptr; throw std::runtime_error("cannot open markers output"); }
      std::atexit(finish_capture);
      if (!c.check(cuptiGetVersion(&c.version), "get version")) { result = 0; c.status(false); return; }
      uint8_t per_thread = 0; size_t attribute_size = sizeof per_thread; // Global buffers avoid one held buffer per application thread.
      if (!c.check(cuptiActivitySetAttribute(CUPTI_ACTIVITY_ATTR_PER_THREAD_ACTIVITY_BUFFER, &attribute_size, &per_thread), "global buffers") ||
          !c.check(cuptiActivityRegisterCallbacks(request_buffer, complete_buffer), "register callbacks")) {
        result = 0; c.status(false); return;
      }
      if (c.layers && !c.check(cuptiActivityEnableCudaEventDeviceTimestamps(1), "enable CUDA event timestamps")) {
        result = 0; c.status(false); return;
      }
      c.worker = std::thread([&c] { c.run_worker(); });
      for (auto kind : {CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, CUPTI_ACTIVITY_KIND_MEMCPY,
                        CUPTI_ACTIVITY_KIND_MEMSET, CUPTI_ACTIVITY_KIND_DRIVER, CUPTI_ACTIVITY_KIND_SYNCHRONIZATION}) {
        if (!c.check(cuptiActivityEnable(kind), "enable activity")) { result = 0; break; }
        c.enabled.push_back(kind);
      }
      if (c.layers && result != 0) {
        // Runtime API detail and CUSTOM0 mappings are opt-in aligned layers.
        // CUPTI emits runtime mappings for runtime-launched kernels/events.
        for (auto kind : {CUPTI_ACTIVITY_KIND_RUNTIME, CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION, CUPTI_ACTIVITY_KIND_CUDA_EVENT}) {
          if (!c.check(cuptiActivityEnable(kind), "enable aligned activity")) { result = 0; break; }
          c.enabled.push_back(kind);
        }
      }
      if (c.provenance && result != 0) {
        c.graph_nodes = std::fopen((c.directory + "/graphnodes-" + std::to_string(c.pid) + ".jsonl").c_str(), "w");
        if (!c.graph_nodes) { c.fail("cannot open graph node output"); result = 0; }
        else if (!c.check(cuptiSubscribe(&c.graph_subscriber, graph_resource, &c), "subscribe graph resources")) result = 0;
        else {
          c.graph_subscribed = true;
          for (auto cbid : {CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED, CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED})
            if (!c.check(cuptiEnableCallback(1, c.graph_subscriber, CUPTI_CB_DOMAIN_RESOURCE, cbid), "enable graph resource callback")) result = 0;
        }
      }
      c.initialized = result != 0;
      c.control = std::thread([&c] {
        std::unique_lock<std::mutex> lock(c.control_mutex);
        while (!c.control_cv.wait_for(lock, std::chrono::milliseconds(c.flush_ms), [&c] { return c.stop_control.load(); })) {
          lock.unlock(); c.check(cuptiActivityFlushAll(0), "periodic flush"); lock.lock();
        }
      });
    } catch (const std::exception& e) {
      c.fail(e.what()); c.initialized = false; result = 0;
      // Once started, the writer exclusively owns record counts and status I/O.
      if (!c.worker.joinable()) c.status(false);
    }
  });
  return result;
}

// ctypes-facing thread-local CUSTOM0 stack. No disk I/O or CUDA
// synchronization occurs here. Callers must balance pushes/pops on the same thread.
extern "C" int dl_alchemy_push(uint64_t external_id) {
  Collector* c = collector;
  if (!c || getpid() != c->pid || !c->initialized || !c->layers || c->stop_control) return -1;
  auto result = cuptiActivityPushExternalCorrelationId(CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, external_id);
  if (result == CUPTI_SUCCESS && c->provenance) {
    try { external_stack.push_back(external_id); }
    catch (...) {
      uint64_t ignored = 0;
      c->check(cuptiActivityPopExternalCorrelationId(CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, &ignored), "rollback external push");
      c->fail("cannot retain graph source external ID"); return -1;
    }
  }
  return static_cast<int>(result);
}
extern "C" int dl_alchemy_pop() {
  Collector* c = collector;
  if (!c || getpid() != c->pid || !c->initialized || !c->layers || c->stop_control) return -1;
  uint64_t external_id = 0;
  auto result = cuptiActivityPopExternalCorrelationId(CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, &external_id);
  if (result == CUPTI_SUCCESS && c->provenance) {
    if (external_stack.empty() || external_stack.back() != external_id) {
      external_stack.clear(); c->fail("graph source external stack mismatch");
    } else external_stack.pop_back();
  }
  return static_cast<int>(result);
}
