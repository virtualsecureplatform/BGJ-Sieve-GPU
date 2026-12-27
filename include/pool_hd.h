#ifndef __POOL_HD_H
#define __POOL_HD_H
#include <stdexcept>
#include <vector>

#include "lattice.h"
#include "sampler.h"
#include "UidTable.h"
#include "../dep/g6k/thread_pool.hpp"


#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <unordered_set>

void _start_ck_allocator();
void _destory_ck_allocator();
void report_host_memory(const char *phase, long csd = -1);
int _gpu_numa_host_alloc(void **ptr, size_t alignment, size_t nbytes);

struct cudaDeviceProp;
struct local_data_t;
struct boost_data_t;
struct dhb_buffer_t;
struct dhr_buffer_t;
template <class logger_t> struct pwc_manager_tmpl;
template <class logger_t> struct bwc_manager_tmpl;
template <class logger_t> struct swc_manager_tmpl;
#if ENABLE_PROFILING
struct pwc_logger_t;
struct bwc_logger_t;
struct swc_logger_t;
typedef pwc_manager_tmpl<pwc_logger_t> pwc_manager_t;
typedef bwc_manager_tmpl<bwc_logger_t> bwc_manager_t;
typedef swc_manager_tmpl<swc_logger_t> swc_manager_t;
#else
typedef pwc_manager_tmpl<int> pwc_manager_t;
typedef bwc_manager_tmpl<int> bwc_manager_t;
typedef swc_manager_tmpl<int> swc_manager_t;
#endif

// A bucketing task contributes at most taskVecs entries to one logical
// bucket. Since HBM slots hold 8192 vectors, one contribution crosses at most
// nine slots with today's 65536-vector tasks. Keep headroom for future sizes.
static constexpr int bwc_gpu_write_max_spans = 16;

struct bwc_gpu_write_desc_t {
    int32_t enabled = 0;
    int32_t device_ptr = -1;
    int32_t entry_size = 0;
    int32_t write_size = 0;
    int32_t stage_begin = 0;
    int32_t num_spans = 0;
    int32_t span_end[bwc_gpu_write_max_spans] = {};
    int32_t *d_norm[bwc_gpu_write_max_spans] = {};
    int8_t *d_vec[bwc_gpu_write_max_spans] = {};
};

#include <sys/time.h>

#if ENABLE_PROFILING
#include <unistd.h>
#include <sys/resource.h>

#define cond_lg_init(_cond)                         \
    struct timeval              __ev_init_time;     \
    if ((logger->_log_prefix & 0xff00) == 0x7700) { \
        if (logger->_ll >= 3 && (_cond)) {          \
            gettimeofday(&__ev_init_time, NULL);    \
            if (logger->_ll >= 4) {                 \
                if (__FUNCTION__[0] != '_') logger->dbg("\033[32menter keyfunc %s", __FUNCTION__);  \
                else logger->dbg("\033[35menter keyfunc %s", __FUNCTION__); \
            }                                       \
        }                                           \
    } else if (_cond) logger->init(__FUNCTION__);   \

#define cond_lg_exit(_cond)                                     \
    struct timeval              __ev_exit_time;                 \
    if ((logger->_log_prefix & 0xff00) == 0x7700 && (_cond)) {  \
        double elapsed;                                         \
        if (logger->_ll >= 3) {                                 \
            gettimeofday(&__ev_exit_time, NULL);                \
            elapsed = (__ev_exit_time.tv_sec - __ev_init_time.tv_sec) +                          \
                      (__ev_exit_time.tv_usec - __ev_init_time.tv_usec) * 1e-6;                  \
            if (logger->_ll >= 4) {                                                              \
                if (__FUNCTION__[0] != '_')                                                      \
                    logger->dbg("\033[32mexit keyfunc %s, %.3fms", __FUNCTION__, elapsed * 1e3); \
                else logger->dbg("\033[35mexit keyfunc %s, %.3fms", __FUNCTION__, elapsed * 1e3);\
            }                                                                                    \
        }                                                                                        \
    } else if (_cond) logger->exit(__FUNCTION__)

#define lg_exit() cond_lg_exit(true)
#define lg_init() cond_lg_init(true)

#define lg_report()        logger->report(__FUNCTION__)
#define lg_err(_fmt, ...)  if (logger->_ll >= 0) logger->err("%s: " _fmt, __FUNCTION__, ##__VA_ARGS__)
#define lg_warn(_fmt, ...) if (logger->_ll >= 1) logger->warn("%s: " _fmt, __FUNCTION__, ##__VA_ARGS__)
#define lg_info(_fmt, ...) if (logger->_ll >= 2) logger->info("%s: " _fmt, __FUNCTION__, ##__VA_ARGS__)
#define lg_dbg(_fmt, ...)  if (logger->_ll >= 3) logger->dbg("%s: " _fmt, __FUNCTION__, ##__VA_ARGS__)

constexpr bool str_equal(const char *a, const char *b) {
    return *a == *b && (*a == '\0' || str_equal(a + 1, b + 1));
}

#include <cstdarg>

struct generic_logger_t {
    static constexpr int ll_err  = 1;
    static constexpr int ll_warn = 2;
    static constexpr int ll_info = 3;
    static constexpr int ll_dbg  = 4;

    generic_logger_t();
    ~generic_logger_t();

    inline virtual int log_level() { return _ll; }
    inline virtual uint64_t log_prefix() { return _log_prefix; }

    inline void stop() {
        this->_stop_log = 1;
        if (this->log_thread) {
            this->log_thread->join();
            this->_stop_log = 0;
            this->info("logger_t::stop: logger stopped");
            this->_stop_log = 1;
            delete this->log_thread;
            this->log_thread = NULL;
        }
    }
    inline void start() {
        this->_stop_log = 0;
        if (this->log_thread) this->err("logger_t::start: logger already started");
        else this->log_thread = new std::thread([this](){
            double elapsed = 0.0;
            double report_dur = AUTO_REPORT_DURATION;
            if (const char *env = getenv("HD_AUTO_REPORT_SEC")) {
                double v = atof(env);
                if (v >= 10.0) report_dur = v;
            }
            while (!this->_stop_log) {
                usleep(100000);
                elapsed += 0.1;
                if (elapsed > report_dur) {
                    elapsed = 0.0;
                    this->report(this->_curr_keyfunc);
                }
            }
        });
        this->info("logger_t::start: logger started");
    }

    inline FILE *log_out() { return _log_out; }
    inline FILE *log_err() { return _log_err; }
    inline int set_log_out(FILE *file) {
        if (file == NULL) {
            this->err("logger_t::set_log_out: ignored NULL input");
            return -1;
        }
        if (_log_out != stdout && _log_out != stderr) fclose(_log_out);
        this->_log_out = file;
        return 0;
    }
    inline int set_log_err(FILE *file) {
        if (file == NULL) {
            this->err("logger_t::set_log_err: ignored NULL input");
            return -1;
        }
        if (_log_err != stdout && _log_err != stderr) fclose(_log_err);
        this->_log_err = file;
        return 0;
    }
    inline int set_log_out(const char *filename){
        FILE *file = fopen(filename, "a");
        if (file == NULL) {
            this->err("logger_t::set_log_out: fail to open %s, %s", filename, strerror(errno));
            return -1;
        }
        /// if (_log_out != stdout && _log_out != stderr) fclose(_log_out);
        this->_log_out = file;
        this->info("logger_t::set_log_out: switch log_out to file \'%s\'", filename);
        return 0;
    }
    inline int set_log_err(const char *filename) {
        FILE *file = fopen(filename, "a");
        if (file == NULL) {
            this->err("logger_t::set_log_err: fail to open %s, %s", filename, strerror(errno));
            return -1;
        }
        /// if (_log_err != stdout && _log_err != stderr) fclose(_log_err);
        this->_log_err = file;
        this->info("logger_t::set_log_err: switch log_err to file \'%s\'", filename);
        return 0;
    }
    
    inline void err(const char *__format, ...) {
        if (log_level() < ll_err || _stop_log) return;

        char buf[4096];
        va_list args;
        va_start(args, __format);
        int nbytes = vsnprintf(buf, sizeof(buf), __format, args);
        va_end(args);

        if (nbytes < 0 || nbytes >= sizeof(buf)) this->warn("logger_t::err: message truncated");

        struct timeval tv;
        gettimeofday(&tv, NULL);
        struct tm tm_info;
        localtime_r(reinterpret_cast<time_t *>(&tv.tv_sec), &tm_info);
        char time_buf[64];

        strftime(time_buf, sizeof(time_buf), "%y-%m-%d %H:%M:%S", &tm_info);
        snprintf(time_buf + strlen(time_buf), sizeof(time_buf) - strlen(time_buf), ".%03ld", tv.tv_usec / 1000);

        uint64_t prefix = this->log_prefix();
        fprintf(_log_err, "\033[31m[%s|%s] %s\033[0m\n", (char *)&prefix, time_buf, buf);
        fflush(_log_err);
    }
    inline void warn(const char *__format, ...) {
        if (log_level() < ll_warn || _stop_log) return;

        char buf[4096];
        va_list args;
        va_start(args, __format);
        int nbytes = vsnprintf(buf, sizeof(buf), __format, args);
        va_end(args);

        if (nbytes < 0 || nbytes >= sizeof(buf)) this->warn("logger_t::err: message truncated");

        struct timeval tv;
        gettimeofday(&tv, NULL);
        struct tm tm_info;
        localtime_r(reinterpret_cast<time_t *>(&tv.tv_sec), &tm_info);
        char time_buf[64];

        strftime(time_buf, sizeof(time_buf), "%y-%m-%d %H:%M:%S", &tm_info);
        snprintf(time_buf + strlen(time_buf), sizeof(time_buf) - strlen(time_buf), ".%03ld", tv.tv_usec / 1000);

        uint64_t prefix = this->log_prefix();
        fprintf(_log_err, "\033[33m[%s|%s] %s\033[0m\n", (char *)&prefix, time_buf, buf);
        fflush(_log_err);
    }
    inline void info(const char *__format, ...) {
        if (log_level() < ll_info || _stop_log) return;

        char buf[4096];
        va_list args;
        va_start(args, __format);
        int nbytes = vsnprintf(buf, sizeof(buf), __format, args);
        va_end(args);

        if (nbytes < 0 || nbytes >= sizeof(buf)) this->warn("logger_t::err: message truncated");

        struct timeval tv;
        gettimeofday(&tv, NULL);
        struct tm tm_info;
        localtime_r(reinterpret_cast<time_t *>(&tv.tv_sec), &tm_info);
        char time_buf[64];

        strftime(time_buf, sizeof(time_buf), "%y-%m-%d %H:%M:%S", &tm_info);
        snprintf(time_buf + strlen(time_buf), sizeof(time_buf) - strlen(time_buf), ".%03ld", tv.tv_usec / 1000);

        uint64_t prefix = this->log_prefix();
        fprintf(_log_out, "\033[36m[%s|%s] %s\033[0m\n", (char *)&prefix, time_buf, buf);
        fflush(_log_out);
    }
    inline void dbg(const char *__format, ...) {
        if (log_level() < ll_dbg || _stop_log) return;

        char buf[4096];
        va_list args;
        va_start(args, __format);
        int nbytes = vsnprintf(buf, sizeof(buf), __format, args);
        va_end(args);

        if (nbytes < 0 || nbytes >= sizeof(buf)) this->warn("logger_t::err: message truncated");

        struct timeval tv;
        gettimeofday(&tv, NULL);
        struct tm tm_info;
        localtime_r(reinterpret_cast<time_t *>(&tv.tv_sec), &tm_info);
        char time_buf[64];

        strftime(time_buf, sizeof(time_buf), "%y-%m-%d %H:%M:%S", &tm_info);
        snprintf(time_buf + strlen(time_buf), sizeof(time_buf) - strlen(time_buf), ".%03ld", tv.tv_usec / 1000);

        uint64_t prefix = this->log_prefix();
        fprintf(_log_out, "\033[0m[%s|%s] %s\033[0m\n", (char *)&prefix, time_buf, buf);
        fflush(_log_out);
    }

    inline virtual void init(const char *keyfunc) = 0;
    inline virtual void exit(const char *keyfunc) = 0;
    inline virtual void report(const char *keyfunc) = 0;

    protected:
    static constexpr int _ll = 0;
    static constexpr uint64_t _log_prefix = 0;
    FILE *_log_out = stdout;
    FILE *_log_err = stdout;

    char _curr_keyfunc[32];
    int _stop_log;
    std::thread *log_thread;
};

struct pool_logger_t : public generic_logger_t {
    struct timeval              ev_init_time;
    struct rusage               ev_init_cpu;
    std::atomic<uint64_t>       ev_kernel_us;
    std::atomic<uint64_t>       ev_unpack_us;
    std::atomic<uint64_t>       ev_pack_us;
    std::atomic<uint64_t>       ev_h2d_us;
    std::atomic<uint64_t>       ev_d2h_us;
    std::atomic<uint64_t>       ev_ld_stall_us;
    std::atomic<uint64_t>       ev_h2d_nbytes;
    std::atomic<uint64_t>       ev_d2h_nbytes;
    std::atomic<uint64_t>       ev_vec_nbytes;
    std::atomic<uint32_t>       ev_curr_chunks;
    std::atomic<uint32_t>       ev_total_chunks;

    int num_thread;

    // for ut_checker in sieving
    long exp_batch = 0, max_batch = 0;
    std::atomic<uint64_t>       ev_batch_num;
    std::atomic<uint64_t>       ev_batch_us;
    std::atomic<uint64_t>       ev_batch_rm_ssum;
    std::atomic<uint64_t>       ev_batch_check_ssum;
    std::atomic<uint64_t>       ev_max_table_size;
    std::atomic<uint64_t>       ev_ld_frags;
    std::atomic<uint64_t>       ev_st_frags;
    struct timeval              ev_batch_start;

    inline int log_level() override { return _ll; }
    inline uint64_t log_prefix() override { return _log_prefix; }

    inline void init(const char *keyfunc) override;
    inline void exit(const char *keyfunc) override;
    inline void report(const char *keyfunc) override;

    inline void clear() {
        gettimeofday(&ev_init_time, NULL);
        getrusage(RUSAGE_SELF, &ev_init_cpu);
        ev_kernel_us = ev_unpack_us = ev_pack_us = ev_h2d_us = ev_d2h_us = ev_ld_stall_us = 0;
        ev_h2d_nbytes = ev_d2h_nbytes = ev_vec_nbytes = ev_curr_chunks = ev_total_chunks = 0;
        ev_batch_num = ev_batch_us = ev_batch_rm_ssum = ev_batch_check_ssum = ev_ld_frags = ev_st_frags = ev_max_table_size = 0;
    }

    //private:
    static constexpr int _ll = POOL_HD_LOG_LEVEL;
    static constexpr uint64_t _log_prefix = 'p' + ('o' << 8) + ('o' << 16) + ('l' << 24);
};

struct pwc_logger_t : public generic_logger_t {
    struct timeval              ev_init_time;
    struct rusage               ev_init_cpu;

    inline int log_level() override { return _ll; }
    inline uint64_t log_prefix() override { return _log_prefix; }

    inline void clear() {
        gettimeofday(&ev_init_time, NULL);
        getrusage(RUSAGE_THREAD, &ev_init_cpu);
    }

    inline void init(const char *keyfunc) override {}
    inline void exit(const char *keyfunc) override {}
    inline void report(const char *keyfunc) override {}

    inline virtual int construcion_done() { return _construcion_done; }
    int _construcion_done = 0;

    //private:
    static constexpr int _ll = PWC_LOG_LEVEL;
    static constexpr uint64_t _log_prefix = 'p' + ('w' << 8) + ('c' << 16);
};

#else
#define cond_lg_init(_cond)
#define cond_lg_exit(_cond)
#define lg_init()   
#define lg_exit()    
#define lg_report()
#define lg_err(...)  
#define lg_warn(...) 
#define lg_info(...) 
#define lg_dbg(...)  
#endif

struct Pool_hd_t {
    public:
    // static configurations
    static constexpr long vec_nbytes = POOL_VEC_MAX_DIM;
    static constexpr long host_vec_nbytes = POOL_HOST_VEC_MAX_DIM;
    static constexpr long chunk_max_nvecs = 8192;

    // construction and distructions
    Pool_hd_t();
    Pool_hd_t(Lattice_QP *L);
    ~Pool_hd_t();

    // setup
    int set_basis(Lattice_QP *L);
    int set_num_threads(long num_threads);
    long num_threads() const { return _num_threads; }
    int set_sieving_context(long ind_l, long ind_r);
    int set_boost_depth(long esd);

    // basis
    Lattice_QP *basis;
    uint64_t basis_hash;

    // the hash table
    UidTable *uid_table;

    // access pool with cache via this manager
    pwc_manager_t *pwc_manager;

    // statistics for pool quality
    uint32_t score_stat[65536] = {};

    // sieving status
    long CSD;           // current sieving dimension
    long ESD;           // usually set to 0
    long index_l;       // current sieving context = [index_l, index_r]
    long index_r;       // so CSD is equal to index_r - index_l
    inline double gh2() { return _gh2; }         // gh^2 of L_{[index_l, index_r]}
    inline double gh2_scaled() { return _gh2 * _ratio * _ratio; } 

    // pool operations, in the same time only one operation is allowed

    /// @brief do gaussian sampling and size reduction to collect N vectors in the pool
    /// @note host-only
    int sampling(long N);
    /// @brief shrink the pool size to N
    /// @note host-only
    int shrink(long N);
    /// @brief extend_left
    int extend_left();
    /// @brief shrink left
    int shrink_left();
    /// @brief do insertion
    int insert(long index, double eta, long *pos = NULL, long auto_lll = 1);
    /// @brief show the minimal lift to index
    int show_min_lift(long index);
    /// @brief sync current pool to disk
    int store(bool force = false);
    // MPI helpers operate only at quiescent sieve/dimension boundaries.
    int mpi_retain_owner(int rank, int world);
    int mpi_trim_exact(long target);
    int mpi_compact_dense();
    void mpi_reset_append_hint() { _mpi_append_hint = 0; }
    int mpi_append_records(const uint8_t *records, long count, int record_size, long excluded_chunk = -1);
    /// @brief try to recover the pool from disk
    int load(long log_level = 0);
    // Reconstruct quantized records in the current basis, dropping invalid
    // coordinates/collisions before immutable phase publication.
    int canonicalize_records();
    /// @brief check for dimension lose
    /// @return 0 if passed, -1 otherwise
    int check_dim_lose();
    /// @brief check all, report only
    /// @return 0 if passed, -1 otherwise
    int check(int log_level);

    // sieving
    int bgj1_Sieve_hd();
    int bgj2_Sieve_hd();
    int bgj3_Sieve_hd();
    int bgj3l_Sieve_hd();
    int bgj4_Sieve_hd();

    // hash based insertion
    int dh_insert(long target_index, double eta, double max_time = 0.0, long *pos = NULL, double target_length = 0.0);
    int dh_final(long target_index, double eta, double max_time = 0.0, double target_length = 0.0);

    #if ENABLE_PROFILING
    typedef pool_logger_t logger_t;
    logger_t *logger = NULL;
    #endif

    int down_sieve_flag = 0;
    
    private:
    long _mpi_append_hint = 0;
    long _num_threads;

    // local basis information
    double _gh2;
    int32_t _dhalf;
    int32_t _dshift;
    int8_t *_b_dual = NULL;
    float _ratio;
    float **_b_local = NULL;

    boost_data_t *_boost_data = NULL;

    template <uint32_t Ver> friend struct pdev_traits_t;
    template <class traits> 
    int stream_task_template(int num_devices, cudaDeviceProp device_props[], local_data_t **local_data);
    template <class traits>
    int stream_stat_template(int num_devices, cudaDeviceProp device_props[], local_data_t **local_data);
    
    int _bgj_Sieve_hd(int bgj);

    // update b_local according to current sieving context
    int _update_b_local(float ratio = 0.0f);
    // compute b_local for sieving context with the same ratio
    float **_compute_b_local(long ind_l, long ind_r);
    // update boost data according to current sieving context
    int _update_boost_data();
    
    friend struct sampling_iterator_t;
    int _sampling(int8_t *dst_vec, uint16_t *dst_score, int32_t *dst_norm, uint64_t *dst_u, DGS1d *R);

    friend struct dhb_buffer_t;
    friend struct dhr_buffer_t;
    friend struct dh_bucketer_t;
};


struct chunk_t {
    int32_t id;
    int16_t size;
    uint16_t *score;
    int32_t *norm;
    uint64_t *u;
    int8_t *vec;
};

void _free_chunk(chunk_t *chunk);
void _malloc_chunk(chunk_t *chunk);
void _free_bucket_chunk(chunk_t *chunk);
void _malloc_bucket_chunk(chunk_t *chunk);
bool _pwc_hbm_store(long chunk_id, const chunk_t *chunk, long csd, bool dirty = false);
bool _pwc_hbm_load(long chunk_id, chunk_t *chunk, long csd);
void _pwc_hbm_forget(long chunk_id);
bool _pwc_hbm_writeback_enabled();
bool _pwc_hbm_context_flush_required();
void _pwc_hbm_prepare(long csd);
void _pwc_hbm_reset();
void _pwc_hbm_report(const char *phase, long csd);

struct boost_data_t {
    static constexpr int max_boost_dim = 48;

    float evec[(Pool_hd_t::vec_nbytes + max_boost_dim) * max_boost_dim];
    float igh[max_boost_dim];
    float inorm[max_boost_dim];
};

struct ut_checker_t {
    static constexpr long   default_num_threads = UT_DEFAULT_NUM_THREADS;
    static constexpr long   default_max_chunks  = UT_DEFAULT_MAX_CHUNKS;
    static constexpr long   default_max_uids    = UT_DEFAULT_MAX_UIDS;
    static constexpr double default_batch_ratio = UT_DEFAULT_BATCH_RATIO;
    static constexpr long   table_dram_slimit   = UT_TABLE_DRAM_SLIMIT;

    static constexpr long type_sieve  = 0;
    static constexpr long type_check  = 1;
    static constexpr long type_shrink = 2;
    static constexpr long type_others = 3;

    ut_checker_t(long type, Pool_hd_t *p, UidTable *uid_table, pwc_manager_t *pwc_manager);
    ~ut_checker_t();

    int set_num_threads(long num_threads);
    // Phase-owner only: producers must be stopped and all work drained.
    // 0 success, -1 invalid capacity/busy, -2 allocation failure. Failure
    // leaves both storage and configuration unchanged.
    int set_max_holding(int max_holding);
    int set_exp_batch(long exp_batch);
    inline void set_max_available_id(int *max_available_id) { _max_available_id = max_available_id; }
    inline void set_score_stat(uint32_t *score_stat, pthread_spinlock_t slock) { 
        this->score_stat = score_stat; _score_stat_lock = slock; 
    }
    inline void set_stuck_stat(uint64_t *total_check, uint64_t *total_notin, pthread_spinlock_t stuck_lock) {
        this->total_check = total_check; 
        this->total_notin = total_notin;
        _stuck_lock = stuck_lock;
    }

    int task_commit(chunk_t *chunk);
    int task_commit(uint64_t uid);      /// aborted
    int task_commit(uint64_t *uids, long num_uids);
    int trigger_batch();
    int input_done();
    int batch(long tid, long table_size, long current_hold);
    template <int type, int cross>
    long real_work(long tid, long start, long end);
    long wait_work();

    #if ENABLE_PROFILING
    pool_logger_t *logger;
    #endif

    long _type;
    long _num_threads;
    pthread_spinlock_t _ut_lock;
    thread_pool::thread_pool _ut_pool;
    uint32_t *score_stat;
    pthread_spinlock_t _score_stat_lock;

    /// for sieving stuck detection
    uint64_t *total_check;
    uint64_t *total_notin;
    pthread_spinlock_t _stuck_lock;

    /// for signal handling
    std::mutex _ut_mutex;
    std::condition_variable _ut_cv;
    std::atomic<int> _running_threads{0};
    std::atomic<int> _need_batch{0};
    std::atomic<int> _input_done{0};
    pthread_barrier_t _ut_barrier;

    UidTable *_uid_table;
    pwc_manager_t *_pwc_manager;
    swc_manager_t *_swc_manager;
    
    chunk_t *_to_check = NULL;
    chunk_t *_in_check = NULL;
    long _num_to_check = 0;
    long _num_in_check = 0;

    chunk_t *_red_to_rm = NULL;
    chunk_t *_red_in_rm = NULL;
    long _num_red_to_rm = 0;
    long _num_red_in_rm = 0;

    long _exp_batch = 0;
    long _max_holding = 0;
    void _release_buffers();
    int CSD;

    std::atomic<long> _check_fail{0};

    int *_max_available_id = NULL;
};

template <class logger_t>
struct pwc_manager_tmpl {
    public:
    typedef uint32_t chunk_status_t;
    static constexpr chunk_status_t _ck_loading = 0x80000000;         // loading from disk
    static constexpr chunk_status_t _ck_syncing = 0x40000000;         // syncing to disk
    static constexpr chunk_status_t _ck_caching = 0x20000000;         // cached in memory
    static constexpr chunk_status_t _ck_reading = 0x10000000;         // cache is being used (read-only)
    static constexpr chunk_status_t _ck_writing = 0x08000000;         // cache is being used (read & write)
    static constexpr chunk_status_t _ck_to_sync = 0x04000000;         // need to sync to disk, but not started
    static constexpr chunk_status_t _ck_hbm_dirty = 0x02000000;       // authoritative dirty data is in HBM
    static constexpr chunk_status_t _ck_disk_spill = 0x01000000;      // HBM full: permit disk write
    static constexpr chunk_status_t _ck_size_mask = 2 * Pool_hd_t::chunk_max_nvecs - 1;
    static constexpr chunk_status_t _ck_cache_id_mask = 0x00ffffff;            


    static constexpr int32_t pwc_locks = 256;
    static constexpr long pwc_default_loading_threads = PWC_DEFAULT_LOADING_THREADS;
    static constexpr long pwc_default_syncing_threads = PWC_DEFAULT_SYNCING_THREADS;
    static constexpr long pwc_default_max_cached_chunks = PWC_DEFAULT_MAX_CACHED_CHUNKS;
    static constexpr long pwc_max_parallel_sync_chunks = PWC_MAX_PARALLEL_SYNC_CHUNKS;

    pwc_manager_tmpl();
    pwc_manager_tmpl(long loading_threads, long syncing_threads, long max_cached_chunks,
                     bool compact_vec_norm = false);
    ~pwc_manager_tmpl();

    long num_vec() const;
    /// Number of logical chunks that currently occupy a DRAM cache slot.
    /// Intended for quiescent-boundary telemetry.
    long resident_chunks() const;
    inline long num_chunks() const;     // return _num_chunks
    inline long num_empty() const;      // return __num_deleted_ids
    inline long max_cached_chunks() const;      // return _max_cached_chunks
    inline long base_max_cached_chunks() const { return _base_max_cached_chunks; }
    inline long chunk_size(long chunk_id) const;
    inline chunk_status_t chunk_status(long chunk_id) const;
    #if MULTI_SSD
    inline const char *pfx() const;
    inline const char *dir() const;
    #else
    inline const char* prefix() const;
    #endif

    int set_pool(Pool_hd_t *pool);
    int set_dirname(const char *dirname);
    int set_num_threads(long loading_threads, long syncing_threads);
    int set_max_cached_chunks(long max_cached_chunks);

    /// @brief create a empty chunk, return the chunk_id
    long create_chunk();
    long allocated_cache_chunks() const {
        long n=0;
        for(long i=0;i<_max_cached_chunks;++i) n+=_cached_chunks[i].vec!=nullptr;
        return n;
    }
    // Phase-owner only. No data moves, evictions, or flushes; dirty queue IDs
    // remain logical chunk IDs. All callers must have joined GPU/CPU users.
    void rebalance_cache_quiescent(long limit) {
        if(limit<1 || limit>long(_ck_cache_id_mask)+1 || wait_work())
            throw std::runtime_error("invalid quiescent cache rebalance");
        std::vector<chunk_t> live;
        live.reserve(resident_chunks());
        for(long i=0;i<_max_cached_chunks;++i) {
            const auto &chunk=_cached_chunks[i];
            if(chunk.id<-1) throw std::runtime_error("transient cache descriptor during rebalance");
            if(chunk.id<0) continue;
            const auto state=_chunk_status[chunk.id];
            if((state&(_ck_loading|_ck_syncing|_ck_reading|_ck_writing)) ||
               !(state&_ck_caching) || (state&_ck_cache_id_mask)!=i)
                throw std::runtime_error("busy/inconsistent cache rebalance");
            live.push_back(chunk);
        }
        if(long(live.size())>limit) throw std::runtime_error("cache rebalance would evict live data");
        const long capacity=std::max(limit,_max_cached_chunks);
        chunk_t *replacement=(chunk_t*)calloc(capacity,sizeof(chunk_t));
        if(!replacement) throw std::bad_alloc();
        for(long i=0;i<capacity;++i) replacement[i].id=-1;
        long reclaimed=0;
        for(long i=0;i<_max_cached_chunks;++i)
            if(_cached_chunks[i].id==-1 && _cached_chunks[i].vec) {
                __free_chunk(&_cached_chunks[i]); ++reclaimed;
            }
        for(size_t i=0;i<live.size();++i) {
            replacement[i]=live[i];
            _chunk_status[live[i].id]=(_chunk_status[live[i].id]&~_ck_cache_id_mask)|chunk_status_t(i);
        }
        free(_cached_chunks); _cached_chunks=replacement;
        _cached_chunks_capacity=capacity; _max_cached_chunks=limit;
        _last_cache=live.empty()?0:long(live.size())-1;
        printf("[CACHE-REBALANCE] live=%zu reclaimed=%ld limit=%ld\n",live.size(),reclaimed,limit);
    }
    // Quiescent exact restore only: allocate slots without scheduling disk reads.
    void prepare_exact_restore(long count) {
        if (_compact_vec_norm || _num_chunks || count < 0 || count > _max_cached_chunks)
            throw std::runtime_error("invalid exact restore cache reservation");
        wait_work();
        try { for (long id = 0; id < count; ++id) {
            if (_cached_chunks[id].id != -1)
                throw std::runtime_error("nonempty exact restore cache");
            __malloc_chunk(&_cached_chunks[id]);
            _cached_chunks[id].id = id;
            _cached_chunks[id].size = 0;
            _chunk_status[id] = _ck_caching | _ck_writing | chunk_status_t(id);
            _num_chunks = id+1;
        } } catch (...) { abort_exact_restore(); throw; }
        _num_chunks = count;
        _last_cache = count ? count-1 : 0;
    }
    chunk_t *exact_restore_slot(long id) {
        if (id < 0 || id >= _num_chunks ||
            _chunk_status[id] != (_ck_caching | _ck_writing | chunk_status_t(id)))
            throw std::runtime_error("invalid exact restore slot");
        return &_cached_chunks[id];
    }
    void abort_exact_restore() noexcept {
        // Workers must already be joined. Leave clean, empty slots that the
        // ordinary destructor can release without waiting on a writer.
        for (long id = 0; id < _num_chunks; ++id) {
            _cached_chunks[id].size = 0;
            _chunk_status[id] = _ck_caching | chunk_status_t(id);
        }
    }
    void publish_exact_restore() {
        for (long id = 0; id < _num_chunks; ++id) {
            if (_cached_chunks[id].size <= 0 || _cached_chunks[id].size > Pool_hd_t::chunk_max_nvecs)
                throw std::runtime_error("incomplete exact restore");
            _chunk_status[id] = _ck_caching | chunk_status_t(id);
        }
    }
    // Quiescent partial restore: loads pinned chunks into Zone-0 RAM slots and
    // leaves unpinned chunks on disk (size set via set_partial_disk_size).
    long prepare_partial_restore(long count) {
        if (_compact_vec_norm || _num_chunks || count < 0 || count > long(_ck_cache_id_mask))
            throw std::runtime_error("invalid partial restore reservation");
        wait_work();
        const long max_ram = __pin_prefix_active() ? __pin_prefix_limit() : _max_cached_chunks;
        long next_slot = 0;
        try {
            for (long id = 0; id < count; ++id) {
                const bool pin = !__is_spill_chunk(id) && (next_slot < max_ram);
                if (pin) {
                    if (_cached_chunks[next_slot].id != -1)
                        throw std::runtime_error("nonempty partial restore cache");
                    __malloc_chunk(&_cached_chunks[next_slot]);
                    _cached_chunks[next_slot].id = id;
                    _cached_chunks[next_slot].size = 0;
                    _chunk_status[id] = _ck_caching | _ck_writing | chunk_status_t(next_slot);
                    next_slot++;
                } else {
                    _chunk_status[id] = 0;
                }
                _num_chunks = id + 1;
            }
        } catch (...) { abort_partial_restore(); throw; }
        _num_chunks = count;
        _last_cache = next_slot ? next_slot - 1 : 0;
        return next_slot;
    }
    chunk_t *partial_restore_slot(long id) {
        if (id < 0 || id >= _num_chunks) return nullptr;
        chunk_status_t st = _chunk_status[id];
        if (!(st & _ck_caching)) return nullptr;
        return &_cached_chunks[st & _ck_cache_id_mask];
    }
    void set_partial_disk_size(long id, int size) {
        _chunk_status[id] = chunk_status_t(size);
    }
    void abort_partial_restore() noexcept {
        for (long id = 0; id < _num_chunks; ++id) {
            chunk_status_t st = _chunk_status[id];
            if (st & _ck_caching) {
                long slot = st & _ck_cache_id_mask;
                _cached_chunks[slot].size = 0;
                _chunk_status[id] = _ck_caching | chunk_status_t(slot);
            } else {
                _chunk_status[id] = 0;
            }
        }
    }
    void publish_partial_restore() {
        for (long id = 0; id < _num_chunks; ++id) {
            chunk_status_t st = _chunk_status[id];
            if (st & _ck_caching) {
                long slot = st & _ck_cache_id_mask;
                if (_cached_chunks[slot].size <= 0 || _cached_chunks[slot].size > Pool_hd_t::chunk_max_nvecs)
                    throw std::runtime_error("incomplete partial restore (ram)");
                _chunk_status[id] = _ck_caching | chunk_status_t(slot);
            } else {
                if (st == 0 || st > Pool_hd_t::chunk_max_nvecs)
                    throw std::runtime_error("incomplete partial restore (disk)");
            }
        }
    }
    /// @brief try to prefetch a chunk
    int prefetch(long chunk_id);
    /// @brief will stall until the chunk is ready
    chunk_t *fetch(long chunk_id);
    /// @brief unlock the chunk only
    int release(long chunk_id);
    /// @brief first add the chunk to the list of chunks to sync, then unlock the chunk
    int release_sync(long chunk_id);
    /// @brief sync an in-writing chunk to disk and release it
    int sync_release(long chunk_id);

    /// @brief wait until all tasks are done
    int wait_work();

    /// @brief write out all lazily-deferred dirty chunks (no-op unless HD_LAZY_SYNC)
    int flush();
    bool is_spill_chunk(long chunk_id) const { return __is_spill_chunk(chunk_id); }

    #if ENABLE_PROFILING
    logger_t *logger;
    std::atomic<uint64_t> ev_pwc_fetch{0};
    std::atomic<uint64_t> ev_pwc_cache_hit{0};
    std::atomic<uint64_t> ev_f4w{0};
    std::atomic<uint64_t> ev_f4r{0};
    std::atomic<uint64_t> ev_f4w_hit{0};
    std::atomic<uint64_t> ev_f4r_hit{0};
    std::atomic<uint64_t> ev_ssd_ld{0};
    std::atomic<uint64_t> ev_ssd_st{0};
    #endif

    protected:
    #if MULTI_SSD
    char _dir[32] = {};
    char _pfx[32] = {};
    #else
    char _prefix[32] = {};
    #endif
    Pool_hd_t *_pool;
    int _set_prefix(const char *dirname, const char *basis_prefix);

    long _loading_threads;
    long _syncing_threads;
    thread_pool::thread_pool _loading_pool;
    thread_pool::thread_pool _syncing_pool;
    
    // chunk status
    long _num_chunks;
    chunk_status_t *_chunk_status;
    pthread_spinlock_t _locks[pwc_locks];

    // for chunk deletion
    int *_deleted_ids;
    int _num_deleted_ids;
    pthread_spinlock_t _deleted_ids_lock;

    /// @brief release the chunk and delete it from the pool
    int release_del(long chunk_id);

    // cache
    long _base_max_cached_chunks;
    long _max_cached_chunks;
    long _cached_chunks_capacity;
    chunk_t *_cached_chunks;
    int32_t _last_cache;
    pthread_spinlock_t _cached_chunks_lock;

    std::atomic<int32_t> _num_loading_chunks;
    std::atomic<int32_t> _num_syncing_chunks;
    std::queue<int32_t> _to_sync_chunks;
    std::unordered_set<int32_t> _queued_sync_chunks;
    std::mutex _sync_dispatch_mutex;
    pthread_spinlock_t _to_sync_chunks_lock;

    // Loading/syncing completion is also consumed by the bucket manager.
    // Keep the status bits protected by the existing per-chunk spinlocks and
    // use this mutex/CV only to avoid polling (and, historically, discarding)
    // chunks while an I/O worker is still finishing them.
    std::mutex _chunk_io_mutex;
    std::condition_variable _chunk_io_cv;
    bool __wait_chunk_io(long chunk_id, std::chrono::milliseconds timeout);
    void __notify_chunk_io();

    // Lazy sync (default ON, HD_LAZY_SYNC=0 restores write-through): don't
    // write dirty chunks to SSD on every release; keep them cached
    // (unevictable via _ck_to_sync) and only write on cache pressure or
    // explicit flush (wait_work/store). On single-SSD hosts the per-release
    // write-through saturates the disk and stalls every fetch; write-through
    // only buys mid-dim crash resume (store() still persists at dim ends).
    static bool __lazy_sync_env() {
        const char *e = getenv("HD_LAZY_SYNC");
        return e ? (atoi(e) != 0) : true;
    }
    bool _lazy_sync = __lazy_sync_env();
    static bool __pin_prefix_env() {
        const char *e = getenv("HD_PWC_PIN_PREFIX");
        return e ? (atoi(e) != 0) : false;
    }
    static long __interleave_target_env() {
        const char *e = getenv("HD_PWC_INTERLEAVE_TARGET");
        return e ? atol(e) : 0L;
    }
    bool _pin_prefix = __pin_prefix_env();
    long _interleave_target = __interleave_target_env();
    int32_t _spill_cache = 0;
    static constexpr int32_t _pin_spill_slots = 8192;
    inline bool __pin_prefix_active() const {
        return _hbm_pool_tier && _pin_prefix && _max_cached_chunks > 2 * _pin_spill_slots;
    }
    inline long __pin_prefix_limit() const {
        return _max_cached_chunks - _pin_spill_slots;
    }
    inline bool __is_spill_chunk(long chunk_id) const {
        if (!__pin_prefix_active()) return false;
        const long P = __pin_prefix_limit();
        if (_interleave_target > P) {
            if (chunk_id < 0 || chunk_id >= _interleave_target) return true;
            // Exact Bresenham dispersion: exactly P chunks in [0, T) are pinned (return false)
            return ((chunk_id + 1) * P) / _interleave_target == (chunk_id * P) / _interleave_target;
        }
        return chunk_id >= P;
    }
    static bool __eager_zone1_sync_env() {
        const char *e = getenv("HD_PWC_EAGER_ZONE1_SYNC");
        return e ? (atoi(e) != 0) : true;
    }
    bool _eager_zone1_sync = __eager_zone1_sync_env();
    long _max_parallel_sync_chunks = pwc_max_parallel_sync_chunks;
    // Flat pre-allocated spill backing file (HD_PWC_SPILL_FLAT=1 / HD_BWC_SPILL_FLAT=1)
    // or unified single-file flat pool (HD_PWC_UNIFIED_FLAT=1, deterministic
    // slot = chunk_id, 100% raw int8_t, zero per-chunk files, 1.0x peak disk).
    int _spill_flat_fd = -1;
    char _spill_flat_path[128] = {};
    size_t _flat_slot_bytes = 0;
    int32_t *_flat_slot = nullptr;
    std::atomic<int32_t> _flat_next_slot{0};
    bool _flat_ephemeral = false;
    bool _unified_flat = false;
    bool _unified_read_only = false;
    std::atomic<long> _num_dirty_cached{0};
    pthread_spinlock_t _flat_slot_lock;
    std::vector<int32_t> _flat_free_slots;
    int32_t __alloc_flat_slot() {
        pthread_spin_lock(&_flat_slot_lock);
        if (!_flat_free_slots.empty()) {
            int32_t s = _flat_free_slots.back();
            _flat_free_slots.pop_back();
            pthread_spin_unlock(&_flat_slot_lock);
            return s;
        }
        pthread_spin_unlock(&_flat_slot_lock);
        return _flat_next_slot.fetch_add(1, std::memory_order_relaxed);
    }
    void __free_flat_slot(int32_t slot) {
        if (slot < 0) return;
        pthread_spin_lock(&_flat_slot_lock);
        _flat_free_slots.push_back(slot);
        pthread_spin_unlock(&_flat_slot_lock);
    }
    void enable_flat_spill(const char *path, bool ephemeral);
    public:
    int enable_unified_flat(const char *path, size_t slot_bytes_override, bool read_only, bool truncate_new);
    bool is_unified_flat() const { return _unified_flat; }
    bool is_unified_read_only() const { return _unified_read_only; }
    void set_unified_read_only(bool ro) { _unified_read_only = ro; }
    int unified_fd() const { return _unified_flat ? _spill_flat_fd : -1; }
    size_t flat_slot_bytes() const { return _flat_slot_bytes; }
    protected:
    // Bucket chunks contain only exact int8 vectors and int32 norms.  Pool and
    // solution chunks retain score/u as well.
    bool _compact_vec_norm;
    bool _hbm_pool_tier = false;
    std::atomic<bool> _force_disk_flush{false};
    std::atomic<bool> _draining_sync{false};
    inline void __malloc_chunk(chunk_t *chunk) {
        if (_compact_vec_norm) _malloc_bucket_chunk(chunk);
        else _malloc_chunk(chunk);
    }
    inline void __free_chunk(chunk_t *chunk) {
        if (_compact_vec_norm) _free_bucket_chunk(chunk);
        else _free_chunk(chunk);
    }
    void __drain_sync_queue();

    void __load_chunk(long chunk_id);
    void __sync_chunk(long chunk_id);
    void __signal_sync_done();
    int32_t __fetch_cache_for(long chunk_id);
    void __free_all();

    friend int ut_checker_t::batch(long tid, long table_size, long current_hold);

    private:
    friend int Pool_hd_t::shrink(long N);
    friend int Pool_hd_t::mpi_compact_dense();
    // Only the disposable phase-benchmark frontend uses this access shim.
    // Keep chunk deletion protected for every normal manager caller.
    friend struct phase_bench_pool_access_t;
    friend struct shrink_iterator_t;
};

template <class logger_t> 
inline long pwc_manager_tmpl<logger_t>::num_chunks() const {
    return _num_chunks;
}

template <class logger_t> 
inline long pwc_manager_tmpl<logger_t>::num_empty() const {
    return _num_deleted_ids;
}

template <class logger_t>
inline long pwc_manager_tmpl<logger_t>::max_cached_chunks() const {
    return _max_cached_chunks;
}

template <class logger_t> 
inline long pwc_manager_tmpl<logger_t>::chunk_size(long chunk_id) const {
    chunk_status_t s = _chunk_status[chunk_id];
    if (s & _ck_caching) {
        return _cached_chunks[s & _ck_cache_id_mask].size;
    }

    return s & _ck_size_mask;
}

template <class logger_t> 
inline typename pwc_manager_tmpl<logger_t>::chunk_status_t pwc_manager_tmpl<logger_t>::chunk_status(long chunk_id) const {
    return _chunk_status[chunk_id];
}

#if MULTI_SSD
template <class logger_t>
inline const char *pwc_manager_tmpl<logger_t>::pfx() const {
    return _pfx;
}

template <class logger_t>
inline const char *pwc_manager_tmpl<logger_t>::dir() const {
    return _dir;
}
#else
template <class logger_t> 
inline const char *pwc_manager_tmpl<logger_t>::prefix() const {
    return _prefix;
}
#endif

#if ENABLE_PROFILING

inline void pool_logger_t::init(const char *keyfunc) {
    this->info("\033[0menter keyfunc %s", keyfunc);
    this->clear();
    int keyfunclen = snprintf(_curr_keyfunc, sizeof(_curr_keyfunc), "%s", keyfunc);
    if (keyfunclen < 0 || keyfunclen >= sizeof(_curr_keyfunc)) this->warn("logger_t::init: keyfunc name truncated");

    if (str_equal(keyfunc, "sampling")) {

    } else if (str_equal(keyfunc, "shrink")) {

    } else if (str_equal(keyfunc, "extend_left")) {

    } else if (str_equal(keyfunc, "shrink_left")) {

    } else if (str_equal(keyfunc, "insert")) {

    } else if (str_equal(keyfunc, "show_min_lift")) {

    } else if (str_equal(keyfunc, "store")) {

    } else if (str_equal(keyfunc, "load")) {

    } else if (str_equal(keyfunc, "check_dim_lose")) {

    } else if (str_equal(keyfunc, "check")) {

    } else if (str_equal(keyfunc, "bgj1_Sieve_hd")) {

    } else if (str_equal(keyfunc, "bgj2_Sieve_hd")) {

    } else if (str_equal(keyfunc, "bgj3_Sieve_hd")) {

    } else if (str_equal(keyfunc, "bgj3l_Sieve_hd")) {
        
    } else if (str_equal(keyfunc, "bgj4_Sieve_hd")) {

    } else if (str_equal(keyfunc, "dh_final")) {

    } else if (str_equal(keyfunc, "dh_insert")) {

    } else this->warn("logger_t::init: unknown input \'%s\'", keyfunc);
}

inline void pool_logger_t::exit(const char *keyfunc) {
    _curr_keyfunc[0] = '\0';

    if (str_equal(keyfunc, "sampling")) {

    } else if (str_equal(keyfunc, "shrink")) {

    } else if (str_equal(keyfunc, "extend_left")) {

    } else if (str_equal(keyfunc, "shrink_left")) {

    } else if (str_equal(keyfunc, "insert")) {

    } else if (str_equal(keyfunc, "show_min_lift")) {

    } else if (str_equal(keyfunc, "store")) {

    } else if (str_equal(keyfunc, "load")) {

    } else if (str_equal(keyfunc, "check_dim_lose")) {

    } else if (str_equal(keyfunc, "check")) {

    } else if (str_equal(keyfunc, "bgj1_Sieve_hd")) {

    } else if (str_equal(keyfunc, "bgj2_Sieve_hd")) {

    } else if (str_equal(keyfunc, "bgj3_Sieve_hd")) {

    } else if (str_equal(keyfunc, "bgj3l_Sieve_hd")) {

    } else if (str_equal(keyfunc, "bgj4_Sieve_hd")) {

    } else if (str_equal(keyfunc, "dh_final")) {

    } else if (str_equal(keyfunc, "dh_insert")) {

    } else this->warn("logger_t::exit: unknown input \'%s\'", keyfunc);
    
    this->info("\033[0mexit keyfunc %s", keyfunc);
}

inline void pool_logger_t::report(const char *keyfunc) {
    struct timeval ev_curr_time;
    struct rusage  ev_curr_cpu;
    gettimeofday(&ev_curr_time, NULL);
    getrusage(RUSAGE_SELF, &ev_curr_cpu);
    double elapsed = (ev_curr_time.tv_sec - ev_init_time.tv_sec) + 
                        (ev_curr_time.tv_usec - ev_init_time.tv_usec) * 1e-6;
    double cpu = (ev_curr_cpu.ru_utime.tv_sec - ev_init_cpu.ru_utime.tv_sec) + 
                    (ev_curr_cpu.ru_utime.tv_usec - ev_init_cpu.ru_utime.tv_usec) * 1e-6 + 
                    (ev_curr_cpu.ru_stime.tv_sec - ev_init_cpu.ru_stime.tv_sec) + 
                    (ev_curr_cpu.ru_stime.tv_usec - ev_init_cpu.ru_stime.tv_usec) * 1e-6;
    double avg_load = cpu / elapsed;
    double ld_stall = ev_ld_stall_us * 1e-6;
    double bw = ev_vec_nbytes.load() / elapsed * 0x1p-30;
    double ld_bw = (ev_h2d_nbytes.load() + ev_curr_chunks.load() * 
                            Pool_hd_t::chunk_max_nvecs * 14 + 12) / elapsed * 0x1p-30;
    double h2d = ev_h2d_us * 1e-6;
    double h2d_bw = ev_h2d_nbytes / h2d * 0x1p-30;
    double d2h = ev_d2h_us * 1e-6;
    double d2h_bw = ev_d2h_nbytes / d2h * 0x1p-30;
    double kernel = ev_kernel_us * 1e-6;
    double kernel_bw = ev_vec_nbytes / kernel * 0x1p-30;
    double unpack = ev_unpack_us * 1e-6;
    double unpack_bw = ev_vec_nbytes / unpack * 0x1p-30;
    double pack = ev_pack_us * 1e-6;
    double pack_bw = ev_vec_nbytes / pack * 0x1p-30;
    double dev_bw = ev_vec_nbytes / (kernel + unpack + pack) * 0x1p-30;

    if (str_equal(keyfunc, "sampling")) {
        
    } else if (str_equal(keyfunc, "shrink")) {
        this->info("%d / %d chunks left, elapsed: %.3fs, cpu: %.3fs(avg: %.2f), %d thread(s) working, bw: %.2f GB/s",
                    ev_curr_chunks.load(), ev_total_chunks.load(), elapsed, cpu, avg_load, num_thread, bw);
    } else if (str_equal(keyfunc, "store")) {

    } else if (str_equal(keyfunc, "extend_left") || str_equal(keyfunc, "shrink_left") || 
               str_equal(keyfunc, "load") || str_equal(keyfunc, "check") || str_equal(keyfunc, "insert") ||
               str_equal(keyfunc, "check_dim_lose") || str_equal(keyfunc, "show_min_lift")) {
        this->info("%s: %u / %u chunks done, elapsed: %.3fs, cpu: %.3fs(avg: %.2f), %d thread(s) working, bw: %.2f GB/s",
                    keyfunc, ev_curr_chunks.load(), ev_total_chunks.load(), elapsed, cpu, avg_load, num_thread, ld_bw);
        this->info("load stall: %.3fs, H2D: %.3fs(bw: %.2f GB/s), D2H: %.3fs(bw: %.2f GB/s)", 
                    ld_stall, h2d, h2d_bw, d2h, d2h_bw);
        this->info("kernel: %.3fs(bw: %.2f GB/s), unpack %.3fs(bw: %.2f GB/s), pack %.3fs(bw: %.2f GB/s), device bw: %.2f GB/s", 
                    kernel, kernel_bw, unpack, unpack_bw, pack, pack_bw, dev_bw);
    } else if (str_equal(keyfunc, "bgj1_Sieve_hd") || str_equal(keyfunc, "bgj2_Sieve_hd") || 
               str_equal(keyfunc, "bgj3_Sieve_hd") || str_equal(keyfunc, "bgj3l_Sieve_hd") || str_equal(keyfunc, "bgj4_Sieve_hd")) {
        this->info("max|UT| = 2^%.2f, #batch %d, (avg: %.2fs, #rm %.2f, #check %.2f, E %ld/%ld), ld %.3fK(%.3f frag/s), st %.3fK(%.3f frag/s)",
                    log2(ev_max_table_size.load()), ev_batch_num.load(), ev_batch_us.load() * 1e-6 / (float) ev_batch_num.load(), 
                    ev_batch_rm_ssum.load() / (float) ev_batch_num.load(),
                    ev_batch_check_ssum.load() / (float) ev_batch_num.load(),
                    exp_batch, max_batch,
                    ev_ld_frags.load() * 1e-3, ev_ld_frags.load() * 1e-3 / elapsed,
                    ev_st_frags.load() * 1e-3, ev_st_frags.load() * 1e-3 / elapsed);
    } else if (str_equal(keyfunc, "dh_insert") || str_equal(keyfunc, "dh_final")) {
        
    } else this->warn("logger_t::report: unknown keyfunc \'%s\'", keyfunc);
}


#endif

#include <sys/stat.h>
#include <sys/types.h>

#include <unistd.h>
#include <fcntl.h>

struct unified_pool_meta_t {
    static constexpr uint64_t kMagic = 0x504F4F4C554E4931ULL; // "POOLUNI1"
    uint64_t magic = 0;
    uint64_t basis_hash = 0;
    uint64_t num_chunks = 0;
    uint64_t slot_bytes = 0;
    int32_t  index_l = 0;
    int32_t  index_r = 0;
    int32_t  csd = 0;
    uint32_t flags = 0;
    uint64_t reserved[2] = {};
};

inline bool read_unified_pool_meta(const char *path, unified_pool_meta_t *out) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    unified_pool_meta_t m{};
    size_t n = fread(&m, sizeof(m), 1, fp);
    fclose(fp);
    if (n != 1 || m.magic != unified_pool_meta_t::kMagic || m.slot_bytes == 0 ||
        (m.slot_bytes & 4095ULL) != 0) {
        return false;
    }
    if (out) *out = m;
    return true;
}

inline bool write_unified_pool_meta(const char *path, const unified_pool_meta_t &m) {
    char tmp_path[256];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path);
    int fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    size_t off = 0;
    const char *buf = reinterpret_cast<const char *>(&m);
    while (off < sizeof(m)) {
        ssize_t w = write(fd, buf + off, sizeof(m) - off);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) { close(fd); unlink(tmp_path); return false; }
        off += (size_t)w;
    }
    if (fsync(fd) != 0) { close(fd); unlink(tmp_path); return false; }
    if (close(fd) != 0) { unlink(tmp_path); return false; }
    return rename(tmp_path, path) == 0;
}

int _normalize_chunk(chunk_t *chunk, int CSD);

template <class logger_t> int pwc_manager_tmpl<logger_t>::set_num_threads(long loading_threads, long syncing_threads) {
    struct timeval start, end;
    gettimeofday(&start, NULL);

    this->_loading_threads = loading_threads;
    this->_syncing_threads = syncing_threads;
    this->_loading_pool.resize(loading_threads);
    this->_syncing_pool.resize(syncing_threads);

    gettimeofday(&end, NULL);
    #if ENABLE_PROFILING
    if (logger->construcion_done()) lg_info("num_threads set to %ld(L) %ld(S), %.3fs", loading_threads, syncing_threads,
            (end.tv_sec - start.tv_sec) + (end.tv_usec - start.tv_usec) * 1e-6);
    #endif

    return 0;
}

template <class logger_t> int pwc_manager_tmpl<logger_t>::set_max_cached_chunks(long max_cached_chunks) {
    #if ENABLE_PROFILING
    cond_lg_init(logger->construcion_done());
    #endif
    if (max_cached_chunks <= 0 ||
        max_cached_chunks > (long)_ck_cache_id_mask + 1) {
        fprintf(stderr, "[Error] invalid cache descriptor capacity %ld\n",
                max_cached_chunks);
        #if ENABLE_PROFILING
        cond_lg_exit(logger->construcion_done());
        #endif
        return -1;
    }
    if (max_cached_chunks == this->_max_cached_chunks) {
        cond_lg_exit(logger->construcion_done());
        return 0;
    }
    // shrinking evicts until enough slots are free; lazy-dirty chunks are
    // unevictable, so they must be written out first
    if (_lazy_sync && max_cached_chunks < this->_max_cached_chunks) flush();

    // Cache descriptors are indexed only up to _max_cached_chunks.  The old
    // allocation reserved all 2^24 encodable cache IDs for every manager even
    // though normal profiles use only a few thousand to a few hundred
    // thousand.  Grow on demand so runtime cache resizing remains exact.
    if (max_cached_chunks > _cached_chunks_capacity) {
        chunk_t *resized = (chunk_t *)realloc(
            _cached_chunks, (size_t)max_cached_chunks * sizeof(chunk_t));
        if (!resized) {
            fprintf(stderr,
                    "[Error] cache descriptor allocation for %ld chunks failed\n",
                    max_cached_chunks);
            #if ENABLE_PROFILING
            cond_lg_exit(logger->construcion_done());
            #endif
            return -1;
        }
        _cached_chunks = resized;
        _cached_chunks_capacity = max_cached_chunks;
    }

    constexpr chunk_status_t _ck_busy = _ck_loading | _ck_syncing |
                                          _ck_reading | _ck_writing | _ck_to_sync;
    volatile chunk_status_t *_chunk_status_vol = reinterpret_cast<volatile chunk_status_t *>(_chunk_status);
    volatile chunk_t *_cached_chunks_vol = reinterpret_cast<volatile chunk_t *>(_cached_chunks);

    // need ptr
    #define TRY_LOCK_THEN_FREE_CHUNK(_ck_id, _ck_id_vol)            \
        int32_t _id = _ck_id;                                       \
        if (_id < 0) {                                              \
            pthread_spin_lock(&_cached_chunks_lock);                \
            if (_ck_id_vol == -1) {                                 \
                _ck_id = -2;                                        \
                pthread_spin_unlock(&_cached_chunks_lock);          \
                if (_cached_chunks[ptr].vec) {                      \
                    __free_chunk(&_cached_chunks[ptr]);             \
                }                                                   \
                continue;                                           \
            }                                                       \
            pthread_spin_unlock(&_cached_chunks_lock);              \
        }                                                           \
        if ((_chunk_status[_id] & _ck_busy) == 0) {                 \
            pthread_spin_lock(&_locks[_id % pwc_locks]);            \
            if ((_chunk_status_vol[_id] & _ck_busy) == 0) {         \
                _chunk_status[_id] |= _ck_busy;                     \
                pthread_spin_unlock(&_locks[_id % pwc_locks]);      \
                pthread_spin_lock(&_cached_chunks_lock);            \
                if (_id == _ck_id_vol) {                            \
                    _ck_id = -2;                                    \
                    pthread_spin_unlock(&_cached_chunks_lock);      \
                    chunk_status_t _tmp = _chunk_status[_id];       \
                    _tmp &= ~_ck_cache_id_mask;                     \
                    _tmp |= _cached_chunks[ptr].size;               \
                    _tmp &= (~_ck_busy) & (~_ck_caching);           \
                    _chunk_status[_id] = _tmp;                      \
                    if (_cached_chunks[ptr].vec) {                  \
                        __free_chunk(&_cached_chunks[ptr]);         \
                    }                                               \
                    continue;                                       \
                } else {                                            \
                    _chunk_status[_id] &= ~_ck_busy;                \
                    pthread_spin_unlock(&_cached_chunks_lock);      \
                }                                                   \
            } else pthread_spin_unlock(&_locks[_id % pwc_locks]);   \
        }

    if (max_cached_chunks < this->_max_cached_chunks) {
        long old_max_cached_chunks = this->_max_cached_chunks;
        this->_max_cached_chunks = max_cached_chunks;
        this->_last_cache = _last_cache % max_cached_chunks;
        
        int32_t *cache_to_evict = (int32_t *) malloc((old_max_cached_chunks - max_cached_chunks) * sizeof(int32_t));
        long num_cache_to_evict = 0;

        for (int32_t ptr = max_cached_chunks; ptr < old_max_cached_chunks; ptr++) {
            TRY_LOCK_THEN_FREE_CHUNK(_cached_chunks[ptr].id, _cached_chunks_vol[ptr].id);
            cache_to_evict[num_cache_to_evict] = ptr;
            num_cache_to_evict++;
        }

        struct timeval start, end;
        gettimeofday(&start, NULL);
        while (num_cache_to_evict) {
            int still_using = 0;
            for (long j = 0; j < num_cache_to_evict; j++) {
                int32_t ptr = cache_to_evict[j];
                TRY_LOCK_THEN_FREE_CHUNK(_cached_chunks[ptr].id, _cached_chunks_vol[ptr].id);
                cache_to_evict[still_using] = ptr;
                still_using++;
            }
            num_cache_to_evict = still_using;

            gettimeofday(&end, NULL);
            if ((end.tv_sec - start.tv_sec) + (end.tv_usec - start.tv_usec) * 1e-6 > 10.0) {
                // recover 
                long k = 0;
                for (int32_t ptr = max_cached_chunks; ptr < old_max_cached_chunks; ptr++) {
                    if (ptr == cache_to_evict[k]) {
                        k++;
                        continue;
                    } else {
                        _cached_chunks[ptr].size = 0;
                        _cached_chunks[ptr].score = NULL;
                        _cached_chunks[ptr].norm = NULL;
                        _cached_chunks[ptr].u = NULL;
                        _cached_chunks[ptr].vec = NULL;
                        _cached_chunks[ptr].id = -1;
                    }
                }
                this->_max_cached_chunks = old_max_cached_chunks;
                lg_err("some chunks are still in use after 10 seconds, aborted");
                if (k != num_cache_to_evict) lg_err("assertion k == num_cache_to_evict failed");
                free(cache_to_evict);

                return -1;
            }
        }
        free(cache_to_evict);
    } else {
        for (int32_t ptr = this->_max_cached_chunks; ptr < max_cached_chunks; ptr++) {
            _cached_chunks[ptr].id = -1;
            _cached_chunks[ptr].size = 0;
            _cached_chunks[ptr].score = NULL;
            _cached_chunks[ptr].norm = NULL;
            _cached_chunks[ptr].u = NULL;
            _cached_chunks[ptr].vec = NULL;
        }
        this->_max_cached_chunks = max_cached_chunks;
    }
    #if ENABLE_PROFILING
    if (logger->construcion_done()) lg_info("max_cached_chunks set to %ld", max_cached_chunks);
    cond_lg_exit(logger->construcion_done());
    #endif

    return 0;
}

template <class logger_t> int32_t pwc_manager_tmpl<logger_t>::__fetch_cache_for(long chunk_id) {
    lg_init();
    const bool writeback = _hbm_pool_tier && _pwc_hbm_writeback_enabled() &&
                          !_force_disk_flush.load();
    const chunk_status_t _ck_busy = _ck_loading | _ck_syncing |
        _ck_reading | _ck_writing | (writeback ? 0 : _ck_to_sync);
    volatile chunk_status_t *_chunk_status_vol = reinterpret_cast<volatile chunk_status_t*>(_chunk_status);
    volatile chunk_t *_cached_chunks_vol = reinterpret_cast<volatile chunk_t*>(_cached_chunks);

    const bool pin_active = __pin_prefix_active();
    const bool in_spill_zone = __is_spill_chunk(chunk_id);
    const int32_t zone_lo = pin_active ? (in_spill_zone ? (int32_t)__pin_prefix_limit() : 0) : 0;
    const int32_t zone_hi = pin_active ? (in_spill_zone ? (int32_t)_max_cached_chunks : (int32_t)__pin_prefix_limit()) : (int32_t)_max_cached_chunks;
    const long zone_len = (long)(zone_hi - zone_lo);
    int32_t &clock_hand = in_spill_zone ? _spill_cache : _last_cache;
    int32_t start_id = clock_hand + 1;
    if (start_id < zone_lo || start_id >= zone_hi) start_id = zone_lo;

    const char *timeout_env = getenv("HD_CACHE_WAIT_TIMEOUT_S");
    const long timeout_s = timeout_env ? atol(timeout_env) : 0;
    const auto wait_start = std::chrono::steady_clock::now();
    const long scan_yield_limit = (_flat_ephemeral && _spill_flat_fd >= 0) ? 1024L : (2 * zone_len);
    long scanned = 0;
    for (int32_t cache_id = start_id;; cache_id++) {
        if (cache_id >= zone_hi) cache_id = zone_lo;
        // lazy mode can leave every cached chunk dirty (= unevictable); a
        // full fruitless scan means we must write some out to make progress
        if (++scanned >= scan_yield_limit) {
            scanned = 0;
            if (timeout_s > 0 && std::chrono::steady_clock::now() - wait_start >
                    std::chrono::seconds(timeout_s)) {
                fprintf(stderr, "[cache-wait-timeout] manager=%s kind=%s chunk=%ld "
                        "capacity=%ld loading=%d syncing=%d csd=%d chunks=%ld deleted=%d\n",
                        _pfx, _hbm_pool_tier ? "pool" : (_compact_vec_norm ? "bucket" : "solution"),
                        chunk_id, _max_cached_chunks, (int)_num_loading_chunks.load(),
                        (int)_num_syncing_chunks.load(), _pool ? (int)_pool->CSD : -1,
                        _num_chunks, _num_deleted_ids);
                fflush(stderr);
                abort();
            }
            if (_lazy_sync && !in_spill_zone) __signal_sync_done();
            usleep((_flat_ephemeral && _spill_flat_fd >= 0) ? 100 : 500);
        }

        int32_t old_chunk_id = _cached_chunks[cache_id].id;
        if (old_chunk_id >= 0) {
            chunk_status_t st = _chunk_status[old_chunk_id];
            if (st & _ck_busy) {
                // In Zone 1 (PWC spill ring) or flat-spill BWC, proactively flush dirty
                // slots on eviction scan so loaders never stall behind a full-cache scan.
                if ((in_spill_zone || (_flat_ephemeral && _spill_flat_fd >= 0)) &&
                    (st & _ck_to_sync) &&
                    !(st & (_ck_loading | _ck_syncing | _ck_reading | _ck_writing)) &&
                    _num_syncing_chunks.load() < _max_parallel_sync_chunks) {
                    pthread_spin_lock(&_locks[old_chunk_id % pwc_locks]);
                    chunk_status_t cur = _chunk_status_vol[old_chunk_id];
                    if ((cur & _ck_to_sync) &&
                        !(cur & (_ck_loading | _ck_syncing | _ck_reading | _ck_writing))) {
                        cur &= ~_ck_to_sync;
                        cur |= _ck_syncing;
                        _chunk_status[old_chunk_id] = cur;
                        _num_dirty_cached.fetch_sub(1, std::memory_order_relaxed);
                        pthread_spin_unlock(&_locks[old_chunk_id % pwc_locks]);
                        _num_syncing_chunks++;
                        _syncing_pool.push([=]() { __sync_chunk(old_chunk_id); });
                    } else {
                        pthread_spin_unlock(&_locks[old_chunk_id % pwc_locks]);
                    }
                }
                continue;
            }
        }
        
        if (old_chunk_id == -1) {
            pthread_spin_lock(&_cached_chunks_lock);
            if (_cached_chunks_vol[cache_id].id == -1) {
                _cached_chunks[cache_id].id = chunk_id;
                clock_hand = cache_id;
                pthread_spin_unlock(&_cached_chunks_lock);
                
                _cached_chunks[cache_id].size = _chunk_status[chunk_id] & _ck_size_mask;
                if (_cached_chunks[cache_id].vec) { lg_exit(); return cache_id; }
                __malloc_chunk(&_cached_chunks[cache_id]);
                lg_exit();
                return cache_id;
            }
            pthread_spin_unlock(&_cached_chunks_lock);
        }

        if (old_chunk_id >= 0) {
            pthread_spin_lock(&_locks[old_chunk_id % pwc_locks]);
            if (_chunk_status_vol[old_chunk_id] & _ck_busy) {
                pthread_spin_unlock(&_locks[old_chunk_id % pwc_locks]);
                continue;
            }
            _chunk_status[old_chunk_id] |= _ck_writing | _ck_reading;
            pthread_spin_unlock(&_locks[old_chunk_id % pwc_locks]);
            
            pthread_spin_lock(&_cached_chunks_lock);
            if (old_chunk_id != _cached_chunks_vol[cache_id].id) {
                pthread_spin_unlock(&_cached_chunks_lock);
                pthread_spin_lock(&_locks[old_chunk_id % pwc_locks]);
                _chunk_status[old_chunk_id] &= ~(_ck_writing | _ck_reading);
                pthread_spin_unlock(&_locks[old_chunk_id % pwc_locks]);
                continue;
            }

            const bool dirty = (_chunk_status[old_chunk_id] & _ck_to_sync) != 0;
            const bool stored = _hbm_pool_tier && _pwc_hbm_store(
                old_chunk_id, &_cached_chunks[cache_id], _pool->CSD, dirty);
            if (dirty && !stored) {
                const char *no_spill = getenv("HD_PWC_FAIL_ON_SPILL");
                if (no_spill && atoi(no_spill) != 0 && !_force_disk_flush.load()) {
                    fprintf(stderr, "[PWC-SPILL-FORBIDDEN] chunk=%d csd=%ld: host/HBM cache exhausted; aborting before disk spill\n",
                            old_chunk_id, (long)_pool->CSD);
                    fflush(stderr);
                    abort();
                }
                // Keep the only current copy in host RAM. Spill only this
                // chunk to disk; never evict dirty data on an HBM miss.
                pthread_spin_unlock(&_cached_chunks_lock);
                pthread_spin_lock(&_locks[old_chunk_id % pwc_locks]);
                _chunk_status[old_chunk_id] |= _ck_disk_spill;
                _chunk_status[old_chunk_id] &= ~(_ck_writing | _ck_reading);
                pthread_spin_unlock(&_locks[old_chunk_id % pwc_locks]);
                __signal_sync_done();
                continue;
            }

            _cached_chunks[cache_id].id = chunk_id;
            clock_hand = cache_id;
            pthread_spin_unlock(&_cached_chunks_lock);

            chunk_status_t new_status = _chunk_status[old_chunk_id];
            new_status &= ~_ck_cache_id_mask;
            new_status |= _cached_chunks[cache_id].size;
            new_status &= (~_ck_writing) & (~_ck_caching) & (~_ck_reading);
            if (dirty) {
                new_status &= ~(_ck_to_sync | _ck_disk_spill);
                new_status |= _ck_hbm_dirty;
            }
            pthread_spin_lock(&_locks[old_chunk_id % pwc_locks]);
            _chunk_status[old_chunk_id] = new_status;
            pthread_spin_unlock(&_locks[old_chunk_id % pwc_locks]);

            _cached_chunks[cache_id].size = _chunk_status[chunk_id] & _ck_size_mask;
            lg_exit();
            return cache_id;
        }
    }
}

template <class logger_t> void pwc_manager_tmpl<logger_t>::__load_chunk(long chunk_id) {
    lg_init();
    int32_t cache_id = __fetch_cache_for(chunk_id);
    chunk_t *dst_chunk = &_cached_chunks[cache_id];
    if ((_chunk_status[chunk_id] & _ck_size_mask) == _ck_size_mask) std::abort();
    
    char chunk_filename[256];
    #if MULTI_SSD
    snprintf(chunk_filename, sizeof(chunk_filename), "%s/%s/%s%06lx", _dir, hw::ssd_name(chunk_id), _pfx, chunk_id);
    #else
    snprintf(chunk_filename, sizeof(chunk_filename), "%s%06lx", _prefix, chunk_id);
    #endif

    #if ONE_TIME_IO
    char *meta_data = (char *)(_compact_vec_norm ? (void *)dst_chunk->norm
                                                   : (void *)dst_chunk->score) - 12;
    #else
    char meta_data[12];
    #endif
    const int stored_fields_nbytes = _compact_vec_norm ? 4 : (2 + 4 + 8);

    const bool hbm_loaded = _hbm_pool_tier &&
                           _pwc_hbm_load(chunk_id, dst_chunk, _pool->CSD);
    const bool hbm_dirty = (_chunk_status[chunk_id] & _ck_hbm_dirty) != 0;
    if (hbm_dirty && !hbm_loaded) {
        fprintf(stderr, "[Error] missing authoritative dirty HBM chunk %ld\n", chunk_id);
        abort();
    }
    if ((_chunk_status[chunk_id] & _ck_size_mask) == 0) {
        dst_chunk->size = 0;
        memset(dst_chunk->norm, 0, Pool_hd_t::chunk_max_nvecs * sizeof(int32_t));
        if (!_compact_vec_norm)
            memset(dst_chunk->score, 0, Pool_hd_t::chunk_max_nvecs * sizeof(uint16_t));
    } else if (!hbm_loaded) {
        const long flat_slot = (_spill_flat_fd >= 0)
            ? (_unified_flat ? chunk_id
                             : (_flat_slot ? (long)__atomic_load_n(&_flat_slot[chunk_id], __ATOMIC_ACQUIRE) : -1L))
            : -1L;
        int fd = -1;
        int read_bytes = 0;
        bool open_ok = false;
        if (flat_slot >= 0) {
            open_ok = true;
            const size_t io_bytes = 4096ULL + (size_t)Pool_hd_t::chunk_max_nvecs *
                                              (size_t)(stored_fields_nbytes + _pool->CSD);
            const off_t base_off = (off_t)flat_slot * (off_t)_flat_slot_bytes;
            size_t got = 0;
            while (got < io_bytes) {
                ssize_t r = pread(_spill_flat_fd, meta_data + got, io_bytes - got, base_off + (off_t)got);
                if (r < 0 && errno == EINTR) continue;
                if (r <= 0) break;
                got += (size_t)r;
            }
            read_bytes = (int)got;
        } else {
            fd = open(chunk_filename, O_RDONLY | (ONE_TIME_IO ? O_DIRECT : 0));
            if (fd != -1) {
                open_ok = true;
                #if ONE_TIME_IO
                read_bytes += read(fd, meta_data, 4096 + Pool_hd_t::chunk_max_nvecs *
                                                   (stored_fields_nbytes + _pool->CSD));
                #else
                read_bytes += read(fd, meta_data, 12);
                if (!_compact_vec_norm)
                    read_bytes += read(fd, dst_chunk->score, sizeof(uint16_t) * Pool_hd_t::chunk_max_nvecs);
                read_bytes += read(fd, dst_chunk->norm, sizeof(int32_t) * Pool_hd_t::chunk_max_nvecs);
                if (!_compact_vec_norm)
                    read_bytes += read(fd, dst_chunk->u, sizeof(uint64_t) * Pool_hd_t::chunk_max_nvecs);
                #endif
            }
        }

        if (!open_ok) {
            if (errno != ENOENT) lg_err("open %s failed, %s, treat as empty chunk", chunk_filename, strerror(errno));
            dst_chunk->size = 0;
            memset(dst_chunk->norm, 0, Pool_hd_t::chunk_max_nvecs * sizeof(int32_t));
            if (!_compact_vec_norm)
                memset(dst_chunk->score, 0, Pool_hd_t::chunk_max_nvecs * sizeof(uint16_t));
        } else {
            if (read_bytes < stored_fields_nbytes * Pool_hd_t::chunk_max_nvecs + 12) {
                lg_err("chunk %lx corrupted, treat as empty chunk", chunk_id);
                dst_chunk->size = 0;
                memset(dst_chunk->norm, 0, Pool_hd_t::chunk_max_nvecs * sizeof(int32_t));
                if (!_compact_vec_norm)
                    memset(dst_chunk->score, 0, Pool_hd_t::chunk_max_nvecs * sizeof(uint16_t));
            } else {
                uint16_t read_size = *((uint16_t *)(&meta_data[0]));
                uint64_t read_hash = *((uint64_t *)(&meta_data[2]));
                uint8_t read_l = *((uint8_t *)(&meta_data[10]));
                uint8_t read_r = *((uint8_t *)(&meta_data[11]));

                if (read_size != dst_chunk->size) {
                    lg_err("chunk %lx size validation failed, cache %d, disk %d, ignored", 
                            chunk_id, dst_chunk->size, read_size);
                }
                if (read_hash != _pool->basis_hash) {
                    lg_err("chunk %lx basis hash validation failed, treat as empty chunk", chunk_id);
                    memset(dst_chunk->norm, 0, Pool_hd_t::chunk_max_nvecs * sizeof(int32_t));
                    if (_compact_vec_norm) dst_chunk->size = 0;
                    else memset(dst_chunk->score, 0, Pool_hd_t::chunk_max_nvecs * sizeof(uint16_t));
                }
                if (abs(read_l - _pool->index_l) > 1 || abs(read_r - _pool->index_r) > 1) {
                    lg_err("chunk %lx sieving context validation failed, cache [%ld, %ld], "
                        "disk [%d, %d], treat as empty chunk", chunk_id, _pool->index_l, 
                        _pool->index_r, read_l, read_r);
                    memset(dst_chunk->norm, 0, Pool_hd_t::chunk_max_nvecs * sizeof(int32_t));
                    if (_compact_vec_norm) dst_chunk->size = 0;
                    else memset(dst_chunk->score, 0, Pool_hd_t::chunk_max_nvecs * sizeof(uint16_t));
                }
                #if ONE_TIME_IO
                const int file_csd = (read_r > read_l) ? (int)(read_r - read_l) : (int)_pool->CSD;
                int read_vecs = (read_bytes - 12 - Pool_hd_t::chunk_max_nvecs *
                                                   stored_fields_nbytes) / file_csd;
                if (read_vecs > Pool_hd_t::chunk_max_nvecs) read_vecs = Pool_hd_t::chunk_max_nvecs;
                if (read_vecs < 0) read_vecs = 0;
                #else
                read_bytes = read(fd, dst_chunk->vec, _pool->CSD * Pool_hd_t::chunk_max_nvecs);
                int read_vecs = read_bytes / _pool->CSD;
                #endif
                memset(dst_chunk->norm + read_vecs, 0, (Pool_hd_t::chunk_max_nvecs - read_vecs) * sizeof(int32_t));
                if (!_compact_vec_norm)
                    memset(dst_chunk->score + read_vecs, 0,
                           (Pool_hd_t::chunk_max_nvecs - read_vecs) * sizeof(uint16_t));
            }

            if (fd != -1) close(fd);
        }
    }

    chunk_status_t new_status = _chunk_status[chunk_id];
    new_status |= _ck_caching;
    new_status &= ~_ck_loading;
    new_status &= ~_ck_cache_id_mask;
    new_status |= cache_id;
    if (hbm_dirty) {
        new_status &= ~_ck_hbm_dirty;
        new_status |= _ck_to_sync;
    }
    pthread_spin_lock(&_locks[chunk_id % pwc_locks]);
    _chunk_status[chunk_id] = new_status;
    pthread_spin_unlock(&_locks[chunk_id % pwc_locks]);

    if (hbm_dirty) {
        pthread_spin_lock(&_to_sync_chunks_lock);
        if (_queued_sync_chunks.insert(chunk_id).second) _to_sync_chunks.push(chunk_id);
        pthread_spin_unlock(&_to_sync_chunks_lock);
    }

    #if ENABLE_PROFILING
    if (!hbm_loaded) ev_ssd_ld.fetch_add(1);
    #endif

    _num_loading_chunks--;
    __notify_chunk_io();
    lg_exit();
}

template <class logger_t> void pwc_manager_tmpl<logger_t>::__sync_chunk(long chunk_id) {
    lg_init();
    const char *all_no_spill = getenv("HD_FAIL_ON_SPILL");
    if (all_no_spill && atoi(all_no_spill) && !_force_disk_flush.load()) {
        const char *kind = _hbm_pool_tier ? "pool" : (_compact_vec_norm ? "bucket" : "solution");
        #if MULTI_SSD
        fprintf(stderr, "[CACHE-SPILL-FORBIDDEN] kind=%s directory=%s manager=%s chunk=%ld csd=%ld\n",
                kind, _dir, _pfx, chunk_id, _pool ? _pool->CSD : -1L);
        #else
        fprintf(stderr, "[CACHE-SPILL-FORBIDDEN] kind=%s manager=%s chunk=%ld csd=%ld\n",
                kind, _prefix, chunk_id, _pool ? _pool->CSD : -1L);
        #endif
        fflush(stderr);
        abort();
    }
    const char *no_spill = getenv("HD_PWC_FAIL_ON_SPILL");
    if (_hbm_pool_tier && no_spill && atoi(no_spill) != 0 &&
            !_force_disk_flush.load()) {
        fprintf(stderr, "[PWC-SPILL-FORBIDDEN] chunk=%ld csd=%ld: unforced pool disk write\n",
                chunk_id, (long)_pool->CSD);
        fflush(stderr);
        abort();
    }
    chunk_t *src_chunk = &_cached_chunks[_chunk_status[chunk_id] & _ck_cache_id_mask];

    char chunk_filename[256];
    #if MULTI_SSD
    snprintf(chunk_filename, sizeof(chunk_filename), "%s/%s/%s%06lx", _dir, hw::ssd_name(chunk_id), _pfx, chunk_id);
    #else
    snprintf(chunk_filename, sizeof(chunk_filename), "%s%06lx", _prefix, chunk_id);
    #endif

    #if ONE_TIME_IO
    char *meta_data = (char *)(_compact_vec_norm ? (void *)src_chunk->norm
                                                   : (void *)src_chunk->score) - 12;
    #else
    char meta_data[12];
    #endif
    const int stored_fields_nbytes = _compact_vec_norm ? 4 : (2 + 4 + 8);
    *((uint16_t *)(&meta_data[0])) = (uint16_t) src_chunk->size;
    *((uint64_t *)(&meta_data[2])) = _pool->basis_hash;
    *((uint8_t *)(&meta_data[10])) = (uint8_t) (_pool->index_l);
    *((uint8_t *)(&meta_data[11])) = (uint8_t) (_pool->index_r);

    // HBM is populated at the actual cache-eviction point.  Writing here as
    // well would leave duplicate host/HBM copies after ordinary checkpoint
    // flushes and waste the scarce HBM tier.  Dirty synchronization retains
    // its disk safety copy; the subsequent clean eviction is cached in HBM.
    const bool hbm_stored = false;
    if (_unified_flat && _unified_read_only) {
        fprintf(stderr, "[Error] attempted sync write to read-only unified flat pool (chunk=%ld)\n", chunk_id);
        abort();
    }
    const bool use_flat_write = !hbm_stored && _spill_flat_fd >= 0 &&
                                (_unified_flat || (_flat_slot && (_flat_ephemeral || !_draining_sync.load(std::memory_order_relaxed))));
    if (use_flat_write) {
        long slot = _unified_flat ? chunk_id : (long)__atomic_load_n(&_flat_slot[chunk_id], __ATOMIC_ACQUIRE);
        if (!_unified_flat && slot < 0) slot = (long)__alloc_flat_slot();
        const size_t io_bytes = 4096ULL + (size_t)Pool_hd_t::chunk_max_nvecs *
                                          (size_t)(stored_fields_nbytes + _pool->CSD);
        if (io_bytes > _flat_slot_bytes) {
            fprintf(stderr, "[Error] flat chunk io_bytes %zu exceeds slot_bytes %zu (chunk=%ld, CSD=%ld)\n",
                    io_bytes, _flat_slot_bytes, chunk_id, _pool ? _pool->CSD : -1L);
            abort();
        }
        const off_t base_off = (off_t)slot * (off_t)_flat_slot_bytes;
        size_t sent = 0;
        while (sent < io_bytes) {
            ssize_t w = pwrite(_spill_flat_fd, meta_data + sent, io_bytes - sent, base_off + (off_t)sent);
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) {
                lg_err("flat pwrite chunk %lx slot %ld failed: %s", chunk_id, slot, strerror(errno));
                abort();
            }
            sent += (size_t)w;
        }
        if (!_unified_flat) __atomic_store_n(&_flat_slot[chunk_id], (int32_t)slot, __ATOMIC_RELEASE);
    } else {
        int fd = -1;
        if (!hbm_stored)
            fd = open(chunk_filename, O_WRONLY | O_CREAT | (ONE_TIME_IO ? O_DIRECT : 0), 0644);
        if (!hbm_stored && fd == -1) {
            lg_err("open %s failed, %s, nothing done", chunk_filename, strerror(errno));
            if (_hbm_pool_tier && _pwc_hbm_writeback_enabled()) abort();
        } else if (!hbm_stored) {
            int write_bytes = 0;
            #if ONE_TIME_IO
            write_bytes += write(fd, meta_data, 4096 + Pool_hd_t::chunk_max_nvecs *
                                                    (stored_fields_nbytes + _pool->CSD));
            #else
            write_bytes += write(fd, meta_data, 12);
            if (!_compact_vec_norm)
                write_bytes += write(fd, src_chunk->score, sizeof(uint16_t) * Pool_hd_t::chunk_max_nvecs);
            write_bytes += write(fd, src_chunk->norm, sizeof(int32_t) * Pool_hd_t::chunk_max_nvecs);
            if (!_compact_vec_norm)
                write_bytes += write(fd, src_chunk->u, sizeof(uint64_t) * Pool_hd_t::chunk_max_nvecs);
            write_bytes += write(fd, src_chunk->vec, _pool->CSD * Pool_hd_t::chunk_max_nvecs);
            #endif
            if (write_bytes < stored_fields_nbytes * Pool_hd_t::chunk_max_nvecs +
                              _pool->CSD * Pool_hd_t::chunk_max_nvecs + (ONE_TIME_IO ? 4096 : 12)) {
                lg_err("bytes write to chunk %lx less than expect, ignored", chunk_id);
                if (_hbm_pool_tier && _pwc_hbm_writeback_enabled()) abort();
            }
            if (ftruncate(fd, write_bytes) == -1) {
                if (_hbm_pool_tier && _pwc_hbm_writeback_enabled()) abort();
                #if MULTI_SSD
                lg_err("ftruncate %s/%s/%s%06lx failed, %s, ignored", _dir, hw::ssd_name(chunk_id), _pfx, chunk_id, strerror(errno));
                #else
                lg_err("ftruncate %s%06lx failed, %s, ignored", _prefix, chunk_id, strerror(errno));
                #endif
            }
            if (_hbm_pool_tier && _pwc_hbm_writeback_enabled() &&
                _force_disk_flush.load() && fsync(fd) != 0) abort();
            if (close(fd) != 0 && _hbm_pool_tier && _pwc_hbm_writeback_enabled()) abort();
            if (_flat_slot) {
                int32_t old_slot = __atomic_exchange_n(&_flat_slot[chunk_id], -1, __ATOMIC_ACQ_REL);
                if (old_slot >= 0) __free_flat_slot(old_slot);
            }
        }
    }

    pthread_spin_lock(&_locks[chunk_id % pwc_locks]);
    _chunk_status[chunk_id] &= ~(_ck_syncing | _ck_disk_spill);
    pthread_spin_unlock(&_locks[chunk_id % pwc_locks]);
    _num_syncing_chunks--;
    __notify_chunk_io();
    if (!(_lazy_sync && __pin_prefix_active() && !_draining_sync.load(std::memory_order_relaxed))) {
        const bool bwc_watermark_mode = _flat_ephemeral && _spill_flat_fd >= 0 && _lazy_sync &&
                                        !_draining_sync.load(std::memory_order_relaxed);
        if (!bwc_watermark_mode ||
            _num_dirty_cached.load(std::memory_order_relaxed) >= (_max_cached_chunks * 65) / 100) {
            __signal_sync_done();
        }
    }

    #if ENABLE_PROFILING
    if (!hbm_stored) ev_ssd_st.fetch_add(1);
    #endif

    lg_exit();
}

template <class logger_t>
bool pwc_manager_tmpl<logger_t>::__wait_chunk_io(
        long chunk_id, std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(_chunk_io_mutex);
    return _chunk_io_cv.wait_for(lock, timeout, [this, chunk_id] {
        pthread_spin_lock(&_locks[chunk_id % pwc_locks]);
        const bool idle = (_chunk_status[chunk_id] & (_ck_loading | _ck_syncing)) == 0;
        pthread_spin_unlock(&_locks[chunk_id % pwc_locks]);
        return idle;
    });
}

template <class logger_t>
void pwc_manager_tmpl<logger_t>::__notify_chunk_io() {
    // Pair with the waiter's mutex so a completion between its status check
    // and sleep cannot be lost.
    {
        std::lock_guard<std::mutex> lock(_chunk_io_mutex);
    }
    _chunk_io_cv.notify_all();
}

template <class logger_t> void pwc_manager_tmpl<logger_t>::__signal_sync_done() {
    // Completion callbacks must not contend in simultaneous full-queue scans.
    // A caller already dispatching work will refill the queue; drain() retries.
    std::unique_lock<std::mutex> dispatch(_sync_dispatch_mutex, std::try_to_lock);
    if (!dispatch.owns_lock()) return;
    constexpr chunk_status_t _ck_busy = _ck_loading | _ck_syncing | 
                                        _ck_reading | _ck_writing;
    lg_init();
    pthread_spin_lock(&_to_sync_chunks_lock);
    long queue_size = _to_sync_chunks.size();
    pthread_spin_unlock(&_to_sync_chunks_lock);
    long num_try = 0;

    volatile chunk_status_t *_chunk_status_vol = reinterpret_cast<volatile chunk_status_t*>(_chunk_status);

    while (num_try < queue_size && 
           _num_syncing_chunks.load() < _max_parallel_sync_chunks) {
        pthread_spin_lock(&_to_sync_chunks_lock);
        if (_to_sync_chunks.empty()) {
            pthread_spin_unlock(&_to_sync_chunks_lock);
            break;
        }
        int32_t chunk_id = _to_sync_chunks.front();
        _to_sync_chunks.pop();
        _queued_sync_chunks.erase(chunk_id);
        pthread_spin_unlock(&_to_sync_chunks_lock);

        {
            pthread_spin_lock(&_locks[chunk_id % pwc_locks]);
            chunk_status_t status = _chunk_status_vol[chunk_id];
            if (!(status & _ck_to_sync)) {
                // Includes stale entries whose dirty copy moved to HBM.
                pthread_spin_unlock(&_locks[chunk_id % pwc_locks]);
            } else if ((status & _ck_busy) ||
                       (getenv("HD_FAIL_ON_SPILL") && atoi(getenv("HD_FAIL_ON_SPILL")) &&
                        !_force_disk_flush.load()) ||
                       (_hbm_pool_tier && _pwc_hbm_writeback_enabled() &&
                        !_force_disk_flush.load() && !(status & _ck_disk_spill))) {
                pthread_spin_unlock(&_locks[chunk_id % pwc_locks]);
                pthread_spin_lock(&_to_sync_chunks_lock);
                if (_queued_sync_chunks.insert(chunk_id).second) _to_sync_chunks.push(chunk_id);
                pthread_spin_unlock(&_to_sync_chunks_lock);
            } else {
                status &= ~_ck_to_sync;
                status |= _ck_syncing;
                _chunk_status[chunk_id] = status;
                _num_dirty_cached.fetch_sub(1, std::memory_order_relaxed);
                pthread_spin_unlock(&_locks[chunk_id % pwc_locks]);
                _num_syncing_chunks++;
                _syncing_pool.push([=]() { __sync_chunk(chunk_id); });
            }
        }
        
        num_try++;
    }

    lg_exit();
}

template <class logger_t> void pwc_manager_tmpl<logger_t>::__free_all() {
    lg_init();
    if (_lazy_sync) __drain_sync_queue();
    constexpr chunk_status_t _ck_busy = _ck_loading | _ck_syncing |
                                          _ck_reading | _ck_writing | _ck_to_sync;
    volatile chunk_status_t *_chunk_status_vol = reinterpret_cast<volatile chunk_status_t *>(_chunk_status);
    volatile chunk_t *_cached_chunks_vol = reinterpret_cast<volatile chunk_t *>(_cached_chunks);
    
    int32_t *cache_to_evict = (int32_t *) malloc(_max_cached_chunks * sizeof(int32_t));
    long num_cache_to_evict = 0;

    for (int32_t ptr = 0; ptr < _max_cached_chunks; ptr++) {
        TRY_LOCK_THEN_FREE_CHUNK(_cached_chunks[ptr].id, _cached_chunks_vol[ptr].id);
        cache_to_evict[num_cache_to_evict] = ptr;
        num_cache_to_evict++;
    }

    while (num_cache_to_evict) {
        int still_using = 0;
        for (long j = 0; j < num_cache_to_evict; j++) {
            int32_t ptr = cache_to_evict[j];
            TRY_LOCK_THEN_FREE_CHUNK(_cached_chunks[ptr].id, _cached_chunks_vol[ptr].id);
            cache_to_evict[still_using] = ptr;
            still_using++;
        }
        num_cache_to_evict = still_using;
    }
    free(cache_to_evict);

    lg_exit();

    #undef TRY_LOCK_THEN_FREE_CHUNK
}

template <class logger_t> pwc_manager_tmpl<logger_t>::pwc_manager_tmpl(long loading_threads,
                                                                       long syncing_threads,
                                                                       long max_cached_chunks,
                                                                       bool compact_vec_norm) {
    #if ENABLE_PROFILING
    this->logger = new logger_t();
    #endif

    for (long i = 0; i < pwc_locks; i++) {
        pthread_spin_init(&this->_locks[i], PTHREAD_PROCESS_SHARED);
    }
    pthread_spin_init(&this->_cached_chunks_lock, PTHREAD_PROCESS_SHARED);
    pthread_spin_init(&this->_to_sync_chunks_lock, PTHREAD_PROCESS_SHARED);
    pthread_spin_init(&this->_flat_slot_lock, PTHREAD_PROCESS_SHARED);

    _compact_vec_norm = compact_vec_norm;
    _num_chunks = 0;
    _base_max_cached_chunks = max_cached_chunks;
    _max_cached_chunks = 0;
    _cached_chunks_capacity = 0;
    _cached_chunks = NULL;
    _chunk_status = (chunk_status_t *) malloc((_ck_cache_id_mask + 1) * sizeof(chunk_status_t));

    set_num_threads(loading_threads, syncing_threads);
    if (set_max_cached_chunks(max_cached_chunks)) abort();

    _last_cache = 0;
    _num_loading_chunks.store(0);
    _num_syncing_chunks.store(0);

    _num_deleted_ids = 0;
    _deleted_ids = (int32_t *) malloc((_ck_cache_id_mask + 1) * sizeof(int32_t));
    pthread_spin_init(&this->_deleted_ids_lock, PTHREAD_PROCESS_SHARED);
    
    #if ENABLE_PROFILING
    logger->_construcion_done = 1;
    #endif
}

template <class logger_t> pwc_manager_tmpl<logger_t>::~pwc_manager_tmpl() {
    _syncing_pool.wait_work();
    _loading_pool.wait_work();
    if (_unified_flat) {
        if (!_unified_read_only && _num_chunks > 0) flush();
    } else if ((_hbm_pool_tier && _pwc_hbm_writeback_enabled()) || (_spill_flat_fd >= 0 && !_flat_ephemeral)) {
        flush();
    }
    __free_all();
    if (_spill_flat_fd >= 0) {
        close(_spill_flat_fd);
        _spill_flat_fd = -1;
        if (!_unified_flat && _spill_flat_path[0]) unlink(_spill_flat_path);
    }
    free(_flat_slot);
    _flat_slot = nullptr;
    for (long i = 0; i < pwc_locks; i++) {
        pthread_spin_destroy(&this->_locks[i]);
    }
    pthread_spin_destroy(&this->_cached_chunks_lock);
    pthread_spin_destroy(&this->_to_sync_chunks_lock);
    pthread_spin_destroy(&this->_flat_slot_lock);

    free(_cached_chunks);
    free(_chunk_status);

    free(_deleted_ids);
    pthread_spin_destroy(&this->_deleted_ids_lock);

    #if ENABLE_PROFILING
    if (this->logger) delete this->logger;
    #endif
}

template <class logger_t> pwc_manager_tmpl<logger_t>::pwc_manager_tmpl() : 
                          pwc_manager_tmpl(
                              (getenv("HD_PWC_IO_THREADS") && atoi(getenv("HD_PWC_IO_THREADS")) > 0) ? atoi(getenv("HD_PWC_IO_THREADS")) : pwc_default_loading_threads,
                              (getenv("HD_PWC_IO_THREADS") && atoi(getenv("HD_PWC_IO_THREADS")) > 0) ? atoi(getenv("HD_PWC_IO_THREADS")) : pwc_default_syncing_threads,
                              pwc_default_max_cached_chunks) {}

#if MULTI_SSD
#include <sys/stat.h>
#include <sys/types.h>
#include <cerrno>
#endif

template <class logger_t> int pwc_manager_tmpl<logger_t>::_set_prefix(const char *dirname, const char *basis_prefix) {
    #if MULTI_SSD
    int first_time_set = this->_pfx[0] == '\0';
    int ret = snprintf(this->_dir, sizeof(this->_dir), ".%s", dirname);
    if (ret >= sizeof(this->_dir)) {
        this->_dir[sizeof(this->_dir) - 1] = '\0';
        lg_warn("dir truncated");
    }
    ret = snprintf(this->_pfx, sizeof(this->_pfx), ".%s_", basis_prefix);
    if (ret >= sizeof(this->_pfx)) {
        this->_pfx[sizeof(this->_pfx) - 1] = '\0';
        lg_warn("pfx truncated");
    }
    
    for (int i = 0; i < hw::ssd_num; i++) {
        struct stat st;
        char pdirname[256];
        snprintf(pdirname, 256, ".%s/%s", dirname, hw::ssd_name_list[i]);
        if (stat(pdirname, &st) != 0 || !S_ISDIR(st.st_mode)) {
            lg_err("directory %s not found, aborting", pdirname);
            abort();
        }
    }

    #if ENABLE_PROFILING
    if (logger->construcion_done() && !first_time_set) 
        lg_info("pfx and dir set to %s and %s", this->_pfx, this->_dir);
    #endif
    #else
    int first_time_set = this->_prefix[0] == '\0';
    int ret = snprintf(this->_prefix, sizeof(this->_prefix), ".%s/.%s_", dirname, basis_prefix);
    if (ret >= sizeof(this->_prefix)) {
        this->_prefix[sizeof(this->_prefix) - 1] = '\0';
        lg_warn("prefix truncated");
        return -1;
    }
    
    char pdirname[256];
    snprintf(pdirname, 256, ".%s", dirname); 
    if (mkdir(pdirname, 0755) && errno != EEXIST) {
        lg_warn("mkdir %s failed, %s", pdirname, strerror(errno));
        return -1;
    }

    #if ENABLE_PROFILING
    if (logger->construcion_done() && !first_time_set) lg_info("prefix set to %s", this->_prefix);
    #endif
    #endif

    return 0;
}

template <class logger_t> int pwc_manager_tmpl<logger_t>::set_dirname(const char *dirname) {
    char prefix[9];
    for (long i = 0; i < 8; i++) {
        char c = (char) ((_pool->basis_hash >> (i * 8)) & 0x3f);
        if (c < 26) {
            prefix[i] = 'a' + c;
        } else if (c < 52) {
            prefix[i] = 'A' + c - 26;
        } else if (c < 62) {
            prefix[i] = '0' + c - 52;
        } else if (c == 62) {
            prefix[i] = '&';
        } else {
            prefix[i] = '@';
        }
    }
    prefix[8] = '\0';

    return this->_set_prefix(dirname, prefix);
}

template <class logger_t> void pwc_manager_tmpl<logger_t>::enable_flat_spill(const char *path, bool ephemeral) {
    if (!ONE_TIME_IO || _spill_flat_fd >= 0) return;
    snprintf(_spill_flat_path, sizeof(_spill_flat_path), "%s", path);
    _spill_flat_fd = open(_spill_flat_path, O_RDWR | O_CREAT | O_TRUNC | O_DIRECT, 0644);
    if (_spill_flat_fd < 0) {
        _spill_flat_fd = open(_spill_flat_path, O_RDWR | O_CREAT | O_TRUNC, 0644);
    }
    if (_spill_flat_fd >= 0) {
        const size_t stored_fields_nbytes = _compact_vec_norm ? 4ULL : 14ULL;
        _flat_slot_bytes = ((4096ULL + (size_t)Pool_hd_t::chunk_max_nvecs *
                             (stored_fields_nbytes + (size_t)Pool_hd_t::host_vec_nbytes) + 4095ULL) / 4096ULL) * 4096ULL;
        _flat_slot = (int32_t *)malloc((_ck_cache_id_mask + 1) * sizeof(int32_t));
        if (!_flat_slot) abort();
        memset(_flat_slot, 0xff, (_ck_cache_id_mask + 1) * sizeof(int32_t));
        _flat_next_slot.store(0, std::memory_order_relaxed);
        _flat_ephemeral = ephemeral;
        pthread_spin_lock(&_flat_slot_lock);
        _flat_free_slots.clear();
        pthread_spin_unlock(&_flat_slot_lock);
        fprintf(stderr, "[%s] flat spill backing file enabled: %s (slot=%zu B, ephemeral=%d, max_sync=%ld, eager_z1=%d, pin_prefix=%d, interleave_target=%ld)\n",
                ephemeral ? "bwc" : "pwc", _spill_flat_path, _flat_slot_bytes, (int)ephemeral,
                _max_parallel_sync_chunks, (int)_eager_zone1_sync, (int)_pin_prefix, _interleave_target);
    } else {
        perror("[Warning] failed to open flat spill file; falling back to per-chunk files");
    }
}

template <class logger_t> int pwc_manager_tmpl<logger_t>::enable_unified_flat(
        const char *path, size_t slot_bytes_override, bool read_only, bool truncate_new) {
    if (!ONE_TIME_IO) {
        fprintf(stderr, "[Error] unified flat pool requires ONE_TIME_IO=1\n");
        return -1;
    }
    if (_spill_flat_fd >= 0) {
        if (_unified_flat) return 0;
        fprintf(stderr, "[Error] cannot enable unified flat pool after flat spill is already open\n");
        return -1;
    }
    snprintf(_spill_flat_path, sizeof(_spill_flat_path), "%s", path);
    int flags = read_only ? O_RDONLY : (O_RDWR | O_CREAT | (truncate_new ? O_TRUNC : 0));
    _spill_flat_fd = open(_spill_flat_path, flags | O_DIRECT, 0644);
    if (_spill_flat_fd < 0) {
        _spill_flat_fd = open(_spill_flat_path, flags, 0644);
    }
    if (_spill_flat_fd < 0) {
        perror("[Error] failed to open unified flat pool file");
        return -1;
    }
    const size_t stored_fields_nbytes = _compact_vec_norm ? 4ULL : 14ULL;
    const size_t default_slot_bytes =
        ((4096ULL + (size_t)Pool_hd_t::chunk_max_nvecs *
          (stored_fields_nbytes + (size_t)Pool_hd_t::host_vec_nbytes) + 4095ULL) / 4096ULL) * 4096ULL;
    _flat_slot_bytes = slot_bytes_override ? slot_bytes_override : default_slot_bytes;
    _flat_slot = nullptr;
    _flat_ephemeral = false;
    _unified_flat = true;
    _unified_read_only = read_only;
    fprintf(stderr, "[pwc] unified single-file flat pool enabled: %s (slot=%zu B, ro=%d, max_sync=%ld, eager_z1=%d, pin_prefix=%d)\n",
            _spill_flat_path, _flat_slot_bytes, (int)read_only,
            _max_parallel_sync_chunks, (int)_eager_zone1_sync, (int)_pin_prefix);
    return 0;
}

template <class logger_t> int pwc_manager_tmpl<logger_t>::set_pool(Pool_hd_t *pool) {
    this->_pool = pool;
    this->_hbm_pool_tier = true;
    const char *cache_gb_env = getenv("HD_PWC_CACHE_GB");
    if (cache_gb_env) {
        const double cache_gib = atof(cache_gb_env);
        const uint64_t chunk_nbytes = Pool_hd_t::chunk_max_nvecs *
            (uint64_t)POOL_HOST_VEC_SLOT_NBYTES + (ONE_TIME_IO ? 4096ULL : 0ULL);
        const long chunks = cache_gib > 0.0
            ? (long)(cache_gib * (1ULL << 30) / chunk_nbytes) : 0;
        if (chunks < 256 || chunks > pwc_default_max_cached_chunks) {
            fprintf(stderr, "[Error] HD_PWC_CACHE_GB=%.3f gives invalid "
                    "PWC capacity %ld chunks\n", cache_gib, chunks);
            return -1;
        }
        if (set_max_cached_chunks(chunks)) return -1;
        _base_max_cached_chunks = chunks;
        printf("[cache] runtime PWC cap %.3f GiB (%ld chunks)\n",
               chunks * chunk_nbytes / 1073741824.0, chunks);
    }
    this->set_dirname("pool");
    if (const char *ms_env = getenv("HD_PWC_MAX_SYNC")) {
        long ms = atol(ms_env);
        if (ms >= 1 && ms <= 64) _max_parallel_sync_chunks = ms;
    }
    unified_pool_meta_t existing_meta{};
    const bool has_unified_meta = read_unified_pool_meta(".pool/unified.meta", &existing_meta);
    const char *unified_env = getenv("HD_PWC_UNIFIED_FLAT");
    const bool want_unified = has_unified_meta || (unified_env && atoi(unified_env) != 0);
    if (ONE_TIME_IO && want_unified && _spill_flat_fd < 0) {
        const size_t slot_override = has_unified_meta ? (size_t)existing_meta.slot_bytes : 0ULL;
        const bool trunc_new = !has_unified_meta && !_unified_read_only;
        if (enable_unified_flat(".pool/pool_unified.bin", slot_override, _unified_read_only, trunc_new) != 0) {
            return -1;
        }
    } else {
        const char *flat_env = getenv("HD_PWC_SPILL_FLAT");
        if (ONE_TIME_IO && flat_env && atoi(flat_env) != 0 && _spill_flat_fd < 0) {
            enable_flat_spill(".pool/.spill_flat.bin", false);
        }
    }
    return 0;
}

template <class logger_t> long pwc_manager_tmpl<logger_t>::num_vec() const {
    long ret = 0;
    
    #pragma omp parallel for reduction(+:ret) num_threads(_loading_threads)
    for (long i = 0; i < _num_chunks; i++) {
        long tmp = this->chunk_size(i);
        ret += tmp == _ck_size_mask ? 0 : tmp;
    }

    return ret;
}

template <class logger_t> long pwc_manager_tmpl<logger_t>::resident_chunks() const {
    long ret = 0;
    #pragma omp parallel for reduction(+:ret) num_threads(_loading_threads)
    for (long i = 0; i < _num_chunks; i++)
        if (_chunk_status[i] & _ck_caching) ++ret;
    return ret;
}

template <class logger_t> long pwc_manager_tmpl<logger_t>::create_chunk() {
    lg_init();
    volatile int *_num_deleted_ids_vol_ptr = reinterpret_cast<volatile int *>(&_num_deleted_ids);
    volatile long *_num_chunks_vol_ptr = reinterpret_cast<volatile long *>(&_num_chunks);

    if (_num_deleted_ids) {
        pthread_spin_lock(&_deleted_ids_lock);
        if (*_num_deleted_ids_vol_ptr) {
            long ret = _deleted_ids[--_num_deleted_ids];
            _chunk_status[ret] = 0;
            pthread_spin_unlock(&_deleted_ids_lock);
            lg_exit();
            return ret;
        }
        pthread_spin_unlock(&_deleted_ids_lock);
    }
    for (;;) {
        long chunk_id = _num_chunks;
        pthread_spin_lock(&_locks[chunk_id % pwc_locks]);
        if (*_num_chunks_vol_ptr == chunk_id) {
            // successfully locked
            _chunk_status[chunk_id] = 0;
            _num_chunks++;
            pthread_spin_unlock(&_locks[chunk_id % pwc_locks]);
            lg_exit();
            return chunk_id;
        }
        pthread_spin_unlock(&_locks[chunk_id % pwc_locks]);
    }
}
    
template <class logger_t> int pwc_manager_tmpl<logger_t>::prefetch(long chunk_id) {
    lg_init();
    if (chunk_id >= _num_chunks || chunk_id < 0) { lg_exit(); return 0; }
    if (_chunk_status[chunk_id] == _ck_size_mask) { lg_exit(); return 0; }
    
    constexpr chunk_status_t _ck_already_loaded = _ck_caching | _ck_loading;
    volatile chunk_status_t *_chunk_status_vol = reinterpret_cast<volatile chunk_status_t*>(_chunk_status);

    if (_chunk_status[chunk_id] & _ck_already_loaded) { lg_exit(); return 0; }

    pthread_spin_lock(&_locks[chunk_id % pwc_locks]);
    chunk_status_t status = _chunk_status_vol[chunk_id];
    if (!(status & _ck_already_loaded) && (status != _ck_size_mask) && !(status & (_ck_writing | _ck_reading))) {
        _chunk_status[chunk_id] |= _ck_loading;
        _loading_pool.push([=]() { __load_chunk(chunk_id); });
        _num_loading_chunks++;
    }
    pthread_spin_unlock(&_locks[chunk_id % pwc_locks]);

    lg_exit();
    return 0;
}

template <class logger_t> chunk_t *pwc_manager_tmpl<logger_t>::fetch(long chunk_id) {
    lg_init();
    constexpr chunk_status_t _ck_already_loaded = _ck_caching | _ck_loading;
    constexpr chunk_status_t _ck_busy = _ck_loading | _ck_syncing | 
                                        _ck_reading | _ck_writing;
    volatile chunk_status_t *_chunk_status_vol = reinterpret_cast<volatile chunk_status_t*>(_chunk_status);
    
    if (_chunk_status[chunk_id] == _ck_size_mask) { lg_exit(); return NULL; }

    #if ENABLE_PROFILING
    int first_try = 0x2;
    if (logger_t::_log_prefix == pwc_logger_t::_log_prefix) {
        ev_pwc_fetch.fetch_add(1);
    }
    #endif

    for (;;) {
        #if ENABLE_PROFILING
        if (logger_t::_log_prefix == pwc_logger_t::_log_prefix) first_try >>= 1;
        #endif
        // I choose to poll instead of using condition variable now
        if (!(_chunk_status_vol[chunk_id] & _ck_already_loaded)) {
            pthread_spin_lock(&_locks[chunk_id % pwc_locks]);
            chunk_status_t status = _chunk_status_vol[chunk_id];
            if (!(status & _ck_already_loaded) && !(status & _ck_busy)) {
                if (status == _ck_size_mask) {
                    pthread_spin_unlock(&_locks[chunk_id % pwc_locks]);
                    lg_exit();
                    return NULL;
                }
                _chunk_status[chunk_id] |= _ck_loading;
                _loading_pool.push([=]() { __load_chunk(chunk_id); });
                _num_loading_chunks++;
            }
            pthread_spin_unlock(&_locks[chunk_id % pwc_locks]);
        }
        if ((_chunk_status_vol[chunk_id] & (_ck_busy | _ck_caching)) != _ck_caching) continue;
        pthread_spin_lock(&_locks[chunk_id % pwc_locks]);
        chunk_status_t status = _chunk_status_vol[chunk_id];
        if ((status & (_ck_busy | _ck_caching)) != _ck_caching) {
            pthread_spin_unlock(&_locks[chunk_id % pwc_locks]);
            continue;
        }
        if (status == _ck_size_mask) {
            pthread_spin_unlock(&_locks[chunk_id % pwc_locks]);
            lg_exit();
            return NULL;
        }
        _chunk_status[chunk_id] |= _ck_writing;
        pthread_spin_unlock(&_locks[chunk_id % pwc_locks]);
        lg_exit();
        #if ENABLE_PROFILING
        if (logger_t::_log_prefix == pwc_logger_t::_log_prefix && first_try) ev_pwc_cache_hit.fetch_add(1);
        #endif
        return &_cached_chunks[_chunk_status[chunk_id] & _ck_cache_id_mask];
    }
}

template <class logger_t> int pwc_manager_tmpl<logger_t>::release(long chunk_id) {
    lg_init();
    _chunk_status[chunk_id] &= ~(_ck_writing | _ck_reading);
    lg_exit();

    return 0;
}

template <class logger_t> int pwc_manager_tmpl<logger_t>::release_sync(long chunk_id) {
    lg_init();
    if (_lazy_sync && _eager_zone1_sync && _spill_flat_fd >= 0 &&
        __pin_prefix_active() && __is_spill_chunk(chunk_id)) {
        pthread_spin_lock(&_locks[chunk_id % pwc_locks]);
        chunk_status_t st = _chunk_status[chunk_id];
        st &= ~(_ck_writing | _ck_reading);
        if (!(st & (_ck_loading | _ck_syncing)) &&
            _num_syncing_chunks.load(std::memory_order_relaxed) < _max_parallel_sync_chunks) {
            st &= ~_ck_to_sync;
            st |= _ck_syncing;
            _chunk_status[chunk_id] = st;
            pthread_spin_unlock(&_locks[chunk_id % pwc_locks]);
            _num_syncing_chunks++;
            _syncing_pool.push([=]() { __sync_chunk(chunk_id); });
            lg_exit();
            return 0;
        }
        _chunk_status[chunk_id] = st | _ck_to_sync;
        pthread_spin_unlock(&_locks[chunk_id % pwc_locks]);
        pthread_spin_lock(&_to_sync_chunks_lock);
        if (_queued_sync_chunks.insert(chunk_id).second) _to_sync_chunks.push(chunk_id);
        pthread_spin_unlock(&_to_sync_chunks_lock);
        lg_exit();
        return 0;
    }
    if (_chunk_status[chunk_id] & _ck_to_sync) {
        _chunk_status[chunk_id] &= ~(_ck_writing | _ck_reading);
        lg_exit();
        return 0;
    }

    if (_lazy_sync) {
        // defer the SSD write: mark dirty and queue only. For flat-spill BWC,
        // start proactive async writeback once dirty occupancy reaches 70% so
        // ~30% of BWC RAM stays clean and eviction never stalls.
        pthread_spin_lock(&_to_sync_chunks_lock);
        const bool newly_dirty = (_chunk_status[chunk_id] & _ck_to_sync) == 0;
        _chunk_status[chunk_id] |= _ck_to_sync;
        if (newly_dirty) _num_dirty_cached.fetch_add(1, std::memory_order_relaxed);
        if (_queued_sync_chunks.insert(chunk_id).second) _to_sync_chunks.push(chunk_id);
        _chunk_status[chunk_id] &= ~(_ck_writing | _ck_reading);
        pthread_spin_unlock(&_to_sync_chunks_lock);
        if (_flat_ephemeral && _spill_flat_fd >= 0 &&
            _num_dirty_cached.load(std::memory_order_relaxed) >= (_max_cached_chunks * 70) / 100 &&
            _num_syncing_chunks.load(std::memory_order_relaxed) < _max_parallel_sync_chunks) {
            __signal_sync_done();
        }
        lg_exit();
        return 0;
    }

    pthread_spin_lock(&_to_sync_chunks_lock);
    if (_num_syncing_chunks.load() < _max_parallel_sync_chunks) {
        chunk_status_t new_status = _chunk_status[chunk_id];
        new_status &= ~(_ck_writing | _ck_reading | _ck_to_sync);
        new_status |= _ck_syncing;
        _chunk_status[chunk_id] = new_status;
        _num_syncing_chunks++;
        _syncing_pool.push([=]() { __sync_chunk(chunk_id); });
    } else {
        _chunk_status[chunk_id] |= _ck_to_sync;
        if (_queued_sync_chunks.insert(chunk_id).second) _to_sync_chunks.push(chunk_id);
        _chunk_status[chunk_id] &= ~(_ck_writing | _ck_reading);
    }
    pthread_spin_unlock(&_to_sync_chunks_lock);

    lg_exit();
    return 0;
}

template <class logger_t> int pwc_manager_tmpl<logger_t>::sync_release(long chunk_id) {
    lg_init();

    pthread_spin_lock(&_locks[chunk_id % pwc_locks]);
    chunk_status_t new_status = _chunk_status[chunk_id];
    if (new_status & _ck_to_sync) _num_dirty_cached.fetch_sub(1, std::memory_order_relaxed);
    new_status &= ~(_ck_writing | _ck_reading | _ck_to_sync);
    new_status |= _ck_syncing;
    _chunk_status[chunk_id] = new_status;
    pthread_spin_unlock(&_locks[chunk_id % pwc_locks]);
    _num_syncing_chunks++;
    __sync_chunk(chunk_id);

    lg_exit();
    return 0;
}

template <class logger_t> int pwc_manager_tmpl<logger_t>::release_del(long chunk_id) {
    lg_init();
    if (_hbm_pool_tier) _pwc_hbm_forget(chunk_id);
    if ((_chunk_status[chunk_id] & _ck_syncing) == 0) {
        if (_chunk_status[chunk_id] & _ck_caching) {
            pthread_spin_lock(&_cached_chunks_lock);
            _cached_chunks[_chunk_status[chunk_id] & _ck_cache_id_mask].size = 0;
            _cached_chunks[_chunk_status[chunk_id] & _ck_cache_id_mask].id = -1;
            pthread_spin_unlock(&_cached_chunks_lock);
        }
        if (!((_flat_ephemeral || _unified_flat) && _spill_flat_fd >= 0)) {
            char chunk_filename[256];
            #if MULTI_SSD
            snprintf(chunk_filename, sizeof(chunk_filename), "%s/%s/%s%06lx", _dir, hw::ssd_name(chunk_id), _pfx, chunk_id);
            #else
            snprintf(chunk_filename, sizeof(chunk_filename), "%s%06lx", _prefix, chunk_id);
            #endif
            remove(chunk_filename);
        }

        if (_flat_slot) {
            int32_t old_slot = __atomic_exchange_n(&_flat_slot[chunk_id], -1, __ATOMIC_ACQ_REL);
            if (old_slot >= 0) __free_flat_slot(old_slot);
        }
        pthread_spin_lock(&_locks[chunk_id % pwc_locks]);
        if (_chunk_status[chunk_id] & _ck_to_sync) _num_dirty_cached.fetch_sub(1, std::memory_order_relaxed);
        _chunk_status[chunk_id] = _ck_size_mask;
        pthread_spin_unlock(&_locks[chunk_id % pwc_locks]);

        pthread_spin_lock(&_deleted_ids_lock);
        _deleted_ids[_num_deleted_ids++] = chunk_id;
        pthread_spin_unlock(&_deleted_ids_lock);

        lg_exit();
        return 0;
    } 

    _loading_pool.push([this, chunk_id]() {
        volatile chunk_status_t *_chunk_status_vol = reinterpret_cast<volatile chunk_status_t*>(_chunk_status);
        
        do {} while (_chunk_status_vol[chunk_id] & _ck_syncing);

        if (_chunk_status[chunk_id] & _ck_caching) {
            pthread_spin_lock(&_cached_chunks_lock);
            _cached_chunks[_chunk_status[chunk_id] & _ck_cache_id_mask].size = 0;
            _cached_chunks[_chunk_status[chunk_id] & _ck_cache_id_mask].id = -1;
            pthread_spin_unlock(&_cached_chunks_lock);
        }
        if (!((_flat_ephemeral || _unified_flat) && _spill_flat_fd >= 0)) {
            char chunk_filename[256];
            #if MULTI_SSD
            snprintf(chunk_filename, sizeof(chunk_filename), "%s/%s/%s%06lx", _dir, hw::ssd_name(chunk_id), _pfx, chunk_id);
            #else
            snprintf(chunk_filename, sizeof(chunk_filename), "%s%06lx", _prefix, chunk_id);
            #endif
            remove(chunk_filename);
        }

        if (_flat_slot) {
            int32_t old_slot = __atomic_exchange_n(&_flat_slot[chunk_id], -1, __ATOMIC_ACQ_REL);
            if (old_slot >= 0) __free_flat_slot(old_slot);
        }
        pthread_spin_lock(&_locks[chunk_id % pwc_locks]);
        if (_chunk_status[chunk_id] & _ck_to_sync) _num_dirty_cached.fetch_sub(1, std::memory_order_relaxed);
        _chunk_status[chunk_id] = _ck_size_mask;
        pthread_spin_unlock(&_locks[chunk_id % pwc_locks]);

        pthread_spin_lock(&_deleted_ids_lock);
        _deleted_ids[_num_deleted_ids++] = chunk_id;
        pthread_spin_unlock(&_deleted_ids_lock);
    });

    lg_exit();
    return 0;
}

template <class logger_t> void pwc_manager_tmpl<logger_t>::__drain_sync_queue() {
    const bool prev_drain = _draining_sync.exchange(true);
    for (;;) {
        pthread_spin_lock(&_to_sync_chunks_lock);
        bool empty = _to_sync_chunks.empty();
        pthread_spin_unlock(&_to_sync_chunks_lock);
        if (empty && _num_syncing_chunks.load() == 0) break;
        __signal_sync_done();
        usleep(2000);
    }
    _draining_sync.store(prev_drain);
}

template <class logger_t> int pwc_manager_tmpl<logger_t>::flush() {
    if (_unified_flat && _unified_read_only) return 0;
    // Caller must quiesce mutating workers. Persist resident dirty chunks,
    // then page authoritative HBM and flat-spill copies through the same disk serializer.
    const bool prev_drain = _draining_sync.exchange(true);
    const bool writeback = (_hbm_pool_tier && _pwc_hbm_writeback_enabled()) ||
        (getenv("HD_FAIL_ON_SPILL") && atoi(getenv("HD_FAIL_ON_SPILL")));
    if (writeback) _force_disk_flush.store(true);
    if (_lazy_sync) __drain_sync_queue();
    if (_spill_flat_fd >= 0 && _flat_slot && !_flat_ephemeral && !_unified_flat) {
        // Flush flat-spill chunks in descending slot order and shrink
        // .spill_flat.bin via ftruncate() every 2,048 chunks (~2.7 GiB).
        // This reclaims NVMe space incrementally so peak disk usage during
        // flush stays bounded even at CSD 152-155 on a 3.7 TB volume.
        std::vector<std::pair<int32_t, long>> flat_entries;
        flat_entries.reserve((size_t)_num_chunks);
        for (long id = 0; id < _num_chunks; ++id) {
            int32_t slot = __atomic_load_n(&_flat_slot[id], __ATOMIC_ACQUIRE);
            if (slot >= 0) flat_entries.emplace_back(slot, id);
        }
        std::sort(flat_entries.begin(), flat_entries.end(),
                  [](const std::pair<int32_t, long> &a, const std::pair<int32_t, long> &b) {
                      return a.first > b.first;
                  });
        long flat_flushed = 0;
        const size_t n_flat = flat_entries.size();
        for (size_t idx = 0; idx < n_flat; ++idx) {
            const long id = flat_entries[idx].second;
            if (__atomic_load_n(&_flat_slot[id], __ATOMIC_ACQUIRE) < 0) continue;
            chunk_t *chunk = fetch(id);
            if (!chunk) abort();
            release_sync(id);
            if ((++flat_flushed & 2047L) == 0) {
                __drain_sync_queue();
                int32_t rem_max = -1;
                for (size_t k = idx + 1; k < n_flat; ++k) {
                    if (__atomic_load_n(&_flat_slot[flat_entries[k].second], __ATOMIC_ACQUIRE) >= 0) {
                        rem_max = flat_entries[k].first;
                        break;
                    }
                }
                const off_t new_len = (off_t)(rem_max + 1) * (off_t)_flat_slot_bytes;
                if (ftruncate(_spill_flat_fd, new_len) != 0) {}
            }
        }
        if (flat_flushed) {
            __drain_sync_queue();
            fprintf(stderr, "[pwc] flushed %ld flat-spill chunks to standard .pool files (incremental truncate)\n", flat_flushed);
        }
        if (ftruncate(_spill_flat_fd, 0) != 0) {}
        _flat_next_slot.store(0, std::memory_order_relaxed);
    }
    if (writeback) {
        for (long id = 0; id < _num_chunks; ++id) {
            if (!(_chunk_status[id] & _ck_hbm_dirty)) continue;
            chunk_t *chunk = fetch(id);
            if (!chunk) abort();
            release_sync(id);
        }
        __drain_sync_queue();
        _force_disk_flush.store(false);
    }
    if (_unified_flat && !_unified_read_only && _spill_flat_fd >= 0 && _pool && _num_chunks > 0) {
        // Ensure any deleted hole has a zeroed 4096-byte header on disk.
        void *zero_page = nullptr;
        for (long id = 0; id < _num_chunks; ++id) {
            if (_chunk_status[id] != _ck_size_mask) continue;
            if (!zero_page) {
                if (posix_memalign(&zero_page, 4096, 4096) != 0) abort();
                memset(zero_page, 0, 4096);
            }
            const off_t off = (off_t)id * (off_t)_flat_slot_bytes;
            if (pwrite(_spill_flat_fd, zero_page, 4096, off) != 4096) {
                perror("[Error] unified flat zero-hole pwrite failed");
                abort();
            }
        }
        if (zero_page) free(zero_page);
        const off_t target_len = (off_t)_num_chunks * (off_t)_flat_slot_bytes;
        if (ftruncate(_spill_flat_fd, target_len) != 0) {
            perror("[Error] unified flat ftruncate failed");
            abort();
        }
        if (fdatasync(_spill_flat_fd) != 0) {
            perror("[Warning] unified flat fdatasync failed");
        }
        unified_pool_meta_t meta{};
        meta.magic = unified_pool_meta_t::kMagic;
        meta.basis_hash = _pool->basis_hash;
        meta.num_chunks = (uint64_t)_num_chunks;
        meta.slot_bytes = (uint64_t)_flat_slot_bytes;
        meta.index_l = (int32_t)_pool->index_l;
        meta.index_r = (int32_t)_pool->index_r;
        meta.csd = (int32_t)_pool->CSD;
        meta.flags = 0;
        if (!write_unified_pool_meta(".pool/unified.meta", meta)) {
            perror("[Error] write_unified_pool_meta failed");
            abort();
        }
        fprintf(stderr, "[pwc] unified flat flush: %ld chunks (%.2f GB) synced to %s (CSD=%ld [%ld,%ld])\n",
                _num_chunks, (double)target_len / 1e9, _spill_flat_path,
                _pool->CSD, _pool->index_l, _pool->index_r);
    }
    _draining_sync.store(prev_drain);
    return 0;
}

template <class logger_t> int pwc_manager_tmpl<logger_t>::wait_work() {
    lg_init();
    _syncing_pool.wait_work();
    _loading_pool.wait_work();

    long queue_size = _to_sync_chunks.size();
    if (queue_size && !_lazy_sync) lg_warn("%d chunks to sync after wait done?", queue_size);

    if (_num_loading_chunks.load() || _num_syncing_chunks.load()) {
        lg_warn("wait_work: %d loading and %d syncing after wait done?", 
                _num_loading_chunks.load(), _num_syncing_chunks.load());
        lg_exit();
        return -1;
    } 
    lg_exit();
    return 0;
}

#endif
