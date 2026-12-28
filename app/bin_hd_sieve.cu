#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <execinfo.h>
#include <signal.h>
#include <unistd.h>

#include "../include/pool_hd.h"
#include "../include/pool_hd_device.h"
#include "../include/mpi_sieve.h"
#include "../include/operation_timing.h"

static long configured_pool_threads() {
    static long threads = 0;
    if (threads) return threads;
#if HD_H200X2_256G_CACHE_PROFILE
    threads = 16;
#else
    threads = 8;
#endif
    const char *env = getenv("HD_POOL_THREADS");
    if (env) {
        char *end = NULL;
        long value = strtol(env, &end, 10);
        if (!*env || *end || value < hw::gpu_num || value > 64 ||
            value % hw::gpu_num) {
            fprintf(stderr,
                    "[Error] HD_POOL_THREADS must be a multiple of %d in [%d, 64]\n",
                    hw::gpu_num, hw::gpu_num);
            exit(2);
        }
        threads = value;
    }
    printf("Pool device workers: %ld (HD_POOL_BUFFER_CACHE=%s)\n", threads,
           getenv("HD_POOL_BUFFER_CACHE") ? getenv("HD_POOL_BUFFER_CACHE") : "1");
    return threads;
}

struct task_config_t {
    static constexpr int task_final_sieve = 1;
    static constexpr int task_local_pump  = 2;
    static constexpr int task_dual_hash   = 3;
    static constexpr int task_bkz         = 4;
    static constexpr long val_not_assigned = -999;
    static constexpr long default_final_sieve_ssd = 60;
    static constexpr long default_bkz_sieve_ssd = 100;
    static constexpr long min_dim_for_free = 20;

    int task = 0;
    char basis_file[256] = {};
    char output_file[256] = {};
    /* for final sieve only */
    long min_lifting_dim = val_not_assigned;
    long target_sieving_dim = val_not_assigned;
    long current_sieving_dim = val_not_assigned;
    /* for local pump only */
    long ind_l = val_not_assigned;
    long ind_r = val_not_assigned;
    long start_sieving_dim = 50;
    long max_sieving_dim = val_not_assigned;
    long enable_dual_hash = 0;
    long dual_hash_ratio = val_not_assigned;
    long enable_down_sieve = 0;
    long is_last_pump = 1;
    long pump_jump_step = 0;
    /* for dual hash only */
    long target_position = val_not_assigned;
    /* for bkz only */
    long bkz_sieving_dim = val_not_assigned;
    long bkz_start_index = 0;
    long bkz_stop_index = val_not_assigned;
    long bkz_jump_step = 8;
    long bkz_dim_for_free = 35;
    long bkz_enable_dual_hash = 1;
    long bkz_dual_hash_ratio = 300;

    int show_help(const char *argv0);
    int parse_args(int argc, char **argv);
    int run();

    private:
    int _run_final_sieve();
    int _run_local_pump();
    int _run_dual_hash();
    int _run_bkz();
};

void run_command_file(const char* filename) {
    std::ifstream infile(filename);
    std::string line;
    
    while (std::getline(infile, line)) {
        if (line.empty() || line[0] == '#') continue;
        
        std::vector<std::string> args;
        std::stringstream ss(line);
        std::string arg;
        
        while (ss >> arg) {
            args.push_back(arg);
        }
        
        std::vector<char*> argv;
        for (auto& s : args) {
            argv.push_back(&s[0]);
        }
        
        printf("Executing command: %s\n", line.c_str());
        task_config_t task;
        if (task.parse_args(argv.size(), argv.data()) == 0) {
            if (task.run()) break;
        } else {
            break;
        }

        for (int i = 0; i < hw::ssd_num; i++) {
            char cmd[256];
            snprintf(cmd, 256, "find \".pool/%s/\" -name \".*_*\" -type f -delete 2>/dev/null", hw::ssd_name(i));
            system(cmd);
        }
    }
}

static void crash_backtrace(int sig) {
    void *frames[64];
    const int count = backtrace(frames, 64);
    dprintf(STDERR_FILENO, "[crash] signal=%d backtrace_frames=%d\n", sig, count);
    backtrace_symbols_fd(frames, count, STDERR_FILENO);
    signal(sig, SIG_DFL);
    raise(sig);
}

int main(int argc, char** argv) {
    signal(SIGSEGV, crash_backtrace);
    signal(SIGABRT, crash_backtrace);
    if (argc == 2 && strstr(argv[1], ".cmd")) {
        run_command_file(argv[1]);
        _destroy_pool_hd_device_buffers();
        _destory_ck_allocator();
        return 0;
    }

    printf("Cmd: ");
    for (int i = 0; i < argc; i++) {
        printf("%s ", argv[i]);
    }
    printf("\n");

    task_config_t task;
    int rc = -1;
    if (task.parse_args(argc, argv) == 0) {
        rc = task.run();
    }
    
    _destroy_pool_hd_device_buffers();
    _destory_ck_allocator();

    return rc ? 1 : 0;
}


int task_config_t::show_help(const char *argv0) {
    printf("Usage: %s --input INPUT_FILE --task TASK [OPTIONS]\n", argv0);
    printf("Tasks:\n");

    printf("  sieve:\n");
    printf("    --TSD           Set target sieving dimension\n");
    printf("    --CSD           Set current sieving dimension\n");
    printf("    --MLD           Set min lifting dimension\n\n");
    
    printf("  pump:\n");
    printf("    --ind_l         Set left index of sieving context\n");
    printf("    --ind_r         Set right index of sieving context\n");
    printf("    --MSD           Set max sieving dimension\n");
    printf("    --SSD           Set start sieving dimension\n");
    printf("    --DH            Set dual hash ratio\n");
    printf("    --DS            Set down sieve\n");
    printf("    --output        Set output file\n\n");
    
    printf("  dh:\n");
    printf("    --POS           Set target position\n\n");

    printf("  bkz:\n");
    printf("    --BSD           Set BKZ sieving dimension\n");
    printf("    --JUMP          Set jump step\n");
    printf("    --D4F           Set dimension for free\n");
    printf("    --BDH           Set dual hash ratio\n");
    printf("    --STI           Set start index\n");
    printf("    --STOP_INDEX    Stop after the pump before this index\n\n");

    return 0;
}

int task_config_t::parse_args(int argc, char **argv) {
    if (argc < 2) {
        show_help(argv[0]);
        return -1;
    }

    for (int i = 1; i < argc; i++) {
        if (strcasecmp(argv[i], "--help") == 0 || strcasecmp(argv[i], "-h") == 0) {
            show_help(argv[0]);
            return -1;
        }
    }

    for (int i = 1; i < argc; i++) {
        if (strcasecmp(argv[i], "--task") == 0 || strcasecmp(argv[i], "-t") == 0) {
            if (++i >= argc) {
                printf("Error: missing value for %s\n", argv[i-1]);
                return -1;
            }
            std::string task_name = argv[i];
            if (task_name == "sieve" || task_name == "s") {
                task = task_final_sieve;
            } else if (task_name == "pump" || task_name == "p") {
                task = task_local_pump;
            } else if (task_name == "dh" || task_name == "d") {
                task = task_dual_hash;
            } else if (task_name == "bkz" || task_name == "b") {
                task = task_bkz;
            } else {
                printf("Error: unknown task: %s\n", task_name.c_str());
                return -1;
            }
        }
    }

    if (task == 0) {
        printf("Error: task not specified\n");
        return -1;
    }

    for (int i = 1; i < argc; i++) {
        if (strcasecmp(argv[i], "--input") == 0 || strcasecmp(argv[i], "-i") == 0) {
            if (++i >= argc) {
                printf("Error: missing value for %s\n", argv[i-1]);
                return -1;
            }
            strcpy(basis_file, argv[i]);
        }
    }

    if (basis_file[0] == '\0') {
        if (argv[1][0] != '-') {
            strcpy(basis_file, argv[1]);
        } else {
            printf("Error: input file not specified\n");
            return -1;
        }
    }

    if (task == task_final_sieve) {
        for (int i = 1; i < argc; i++) {
            if (strcasecmp(argv[i], "--TSD") == 0 || strcasecmp(argv[i], "-T") == 0) {
                if (++i >= argc) {
                    printf("Error: missing value for %s\n", argv[i-1]);
                    return -1;
                }
                target_sieving_dim = atoi(argv[i]);
            } else if (strcasecmp(argv[i], "--CSD") == 0 || strcasecmp(argv[i], "-C") == 0) {
                if (++i >= argc) {
                    printf("Error: missing value for %s\n", argv[i-1]);
                    return -1;
                }
                current_sieving_dim = atoi(argv[i]);
            } else if (strcasecmp(argv[i], "--MLD") == 0 || strcasecmp(argv[i], "-M") == 0) {
                if (++i >= argc) {
                    printf("Error: missing value for %s\n", argv[i-1]);
                    return -1;
                }
                min_lifting_dim = atoi(argv[i]);
            } else if (i > 1 && strcasecmp(argv[i], "--input") && strcasecmp(argv[i], "-i") && 
                                strcasecmp(argv[i], "--task") && strcasecmp(argv[i], "-t") && argv[i][0] == '-') {
                printf("Error: invalid option for final sieve task: %s\n", argv[i]);
                return -1;
            }
        }
    }

    if (task == task_local_pump) {
        for (int i = 1; i < argc; i++) {
            if (strcasecmp(argv[i], "--ind_l") == 0 || strcasecmp(argv[i], "-l") == 0) {
                if (++i >= argc) {
                    printf("Error: missing value for %s\n", argv[i-1]);
                    return -1;
                }
                ind_l = atoi(argv[i]);
            } else if (strcasecmp(argv[i], "--ind_r") == 0 || strcasecmp(argv[i], "-r") == 0) {
                if (++i >= argc) {
                    printf("Error: missing value for %s\n", argv[i-1]);
                    return -1;
                }
                ind_r = atoi(argv[i]);
            } else if (strcasecmp(argv[i], "--output") == 0 || strcasecmp(argv[i], "-o") == 0) {
                if (++i >= argc) {
                    printf("Error: missing value for %s\n", argv[i-1]);
                    return -1;
                }
                strcpy(output_file, argv[i]);
            } else if (strcasecmp(argv[i], "--SSD") == 0) {
                if (++i >= argc) {
                    printf("Error: missing value for %s\n", argv[i-1]);
                    return -1;
                }
                start_sieving_dim = atoi(argv[i]);
            } else if (strcasecmp(argv[i], "--MSD") == 0) {
                if (++i >= argc) {
                    printf("Error: missing value for %s\n", argv[i-1]);
                    return -1;
                }
                max_sieving_dim = atoi(argv[i]);
            } else if (strcasecmp(argv[i], "--DH") == 0) {
                enable_dual_hash = 1;
                if (i + 1 < argc && argv[i+1][0] != '-') {
                    dual_hash_ratio = atoi(argv[++i]);
                }
            } else if (strcasecmp(argv[i], "--DS") == 0) {
                enable_down_sieve = 1;
            } else if (i > 1 && strcasecmp(argv[i], "--input") && strcasecmp(argv[i], "-i") && 
                                strcasecmp(argv[i], "--task") && strcasecmp(argv[i], "-t") && argv[i][0] == '-') {
                printf("Error: invalid option for pump task: %s\n", argv[i]);
                return -1;
            }
        }
        if (max_sieving_dim == val_not_assigned) {
            printf("Error: max sieving dimension not specified\n");
            return -1;
        }
        if (output_file[0] == '\0') {
            snprintf(output_file, sizeof(output_file), "%sr", basis_file);
            if (access(output_file, F_OK) == 0) {
                printf("Error: output file unspecified and %s exists\n", output_file);
                return -1;
            } else {
                printf("output file set to default %s\n", output_file);
            }
        }
    }

    if (task == task_dual_hash) {
        for (int i = 1; i < argc; i++) {
            if (strcasecmp(argv[i], "--POS") == 0 || strcasecmp(argv[i], "-P") == 0) {
                if (++i >= argc) {
                    printf("Error: missing value for %s\n", argv[i-1]);
                    return -1;
                }
                target_position = atoi(argv[i]);
            } else if (i > 1 && strcasecmp(argv[i], "--input") && strcasecmp(argv[i], "-i") && 
                                strcasecmp(argv[i], "--task") && strcasecmp(argv[i], "-t") && argv[i][0] == '-') {
                printf("Error: invalid option for dual hash task: %s\n", argv[i]);
                return -1;
            }
        }
    }
    
    if (task == task_bkz) {
        for (int i = 1; i < argc; i++) {
            if (strcasecmp(argv[i], "--BSD") == 0 || strcasecmp(argv[i], "-B") == 0) {
                if (++i >= argc) {
                    printf("Error: missing value for %s\n", argv[i-1]);
                    return -1;
                }
                bkz_sieving_dim = atoi(argv[i]);
            } else if (strcasecmp(argv[i], "--JUMP") == 0 || strcasecmp(argv[i], "-J") == 0) {
                if (++i >= argc) {
                    printf("Error: missing value for %s\n", argv[i-1]);
                    return -1;
                }
                bkz_jump_step = atoi(argv[i]);
            } else if (strcasecmp(argv[i], "--D4F") == 0 || strcasecmp(argv[i], "-F") == 0) {
                if (++i >= argc) {
                    printf("Error: missing value for %s\n", argv[i-1]);
                    return -1;
                }
                bkz_dim_for_free = atoi(argv[i]);
            } else if (strcasecmp(argv[i], "--BDH") == 0) {
                if (++i >= argc) {
                    printf("Error: missing value for %s\n", argv[i-1]);
                    return -1;
                }
                bkz_dual_hash_ratio = atoi(argv[i]);
            } else if (strcasecmp(argv[i], "--STI") == 0) {
                if (++i >= argc) {
                    printf("Error: missing value for %s\n", argv[i-1]);
                    return -1;
                }
                bkz_start_index = atoi(argv[i]);
            } else if (strcasecmp(argv[i], "--STOP_INDEX") == 0) {
                if (++i >= argc) {
                    printf("Error: missing value for %s\n", argv[i-1]);
                    return -1;
                }
                bkz_stop_index = atoi(argv[i]);
            } else if (strcasecmp(argv[i], "--output") == 0 || strcasecmp(argv[i], "-o") == 0) {
                if (++i >= argc) {
                    printf("Error: missing value for %s\n", argv[i-1]);
                    return -1;
                }
                strcpy(output_file, argv[i]);
            } else if (i > 1 && strcasecmp(argv[i], "--input") && strcasecmp(argv[i], "-i") && 
                                strcasecmp(argv[i], "--task") && strcasecmp(argv[i], "-t") && argv[i][0] == '-') {
                printf("Error: invalid option for BKZ task: %s\n", argv[i]);
                return -1;
            }
        }
        if (output_file[0] == '\0') {
            snprintf(output_file, sizeof(output_file), "%sr", basis_file);
            if (access(output_file, F_OK) == 0) {
                printf("Error: output file unspecified and %s exists\n", output_file);
                return -1;
            } else {
                printf("output file set to default %s\n", output_file);
            }
        }
    }

    return 0;
}

#include <time.h>
#include <dirent.h>
#include <sys/stat.h>

int _sieve(Pool_hd_t *p) {
    // Strategy crossover dims are overridable via environment for A/B tuning.
    // Defaults reproduce the original hardcoded schedule exactly:
    //   CSD < bgj2_min           -> bgj1  (1-level bucketing)
    //   bgj2_min <= CSD < bgj3_min -> bgj2 (2-level)
    //   CSD >= bgj3_min          -> bgj3l or bgj3 (3-level; l = disk-streaming)
    static int bgj2_min = -1, bgj3_min = -1, use_bgj3l = -1;
    if (bgj2_min < 0) {
        const char *e;
        bgj2_min  = (e = getenv("HD_BGJ2_MIN_CSD")) ? atoi(e) : 112;
        bgj3_min  = (e = getenv("HD_BGJ3_MIN_CSD")) ? atoi(e) : 144;
        use_bgj3l = (e = getenv("HD_USE_BGJ3L"))    ? atoi(e) : 1;
    }
    int ret = 0;
    if (p->CSD >= bgj3_min) {
        ret = use_bgj3l ? p->bgj3l_Sieve_hd() : p->bgj3_Sieve_hd();
    } else if (p->CSD >= bgj2_min) {
        ret = p->bgj2_Sieve_hd();
    } else {
        ret = p->bgj1_Sieve_hd();
    }
    return ret;
}

int _time_stamp(char dst[256]) {
    time_t now = time(NULL);
    struct tm *local_time = localtime(&now);
    strftime(dst, 256, "%Y-%m-%d-%H-%M-%S", local_time);

    return 0;
}

int _sync_basis(Lattice_QP *L, const char *basis_file, int ind_l, int ind_r) {
    char ts[256];
    _time_stamp(ts);
    char filename[256];
    snprintf(filename, 256, ".%s-%d-%d-%s", basis_file, ind_l, ind_r, ts);
    L->store(filename);

    return 0;
}

int _dir_empty(const char *dirname) {
    DIR *dir = opendir(dirname);
    if (!dir) {
        perror("opendir failed");
        return -1;
    }

    struct dirent *entry;
    int is_empty = 1;

    while ((entry = readdir(dir))) {
        if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0) continue;
        is_empty = 0;
        break;
    }

    closedir(dir);
    return is_empty;
}

int _file_chunk000000(char *filename, const char *dirname) {
    DIR *dir = opendir(dirname);
    if (!dir) {
        fprintf(stderr, "Cannot open directory %s\n", dirname);
        return -1;
    }

    struct dirent *entry;

    while ((entry = readdir(dir))) {
        size_t name_len = strlen(entry->d_name);
        if (name_len >= 6 && strcmp(entry->d_name + name_len - 6, "000000") == 0) {
            if (filename[0]) {
                fprintf(stderr, "Multiple files ending with 000000 found\n");
                closedir(dir);
                return -1;
            } else snprintf(filename, 256, "%s", entry->d_name);
        }
    }
    closedir(dir);

    return 0;
}

int _get_real_context(int *ind_l, int *ind_r, uint64_t &hash) {
    unified_pool_meta_t uni_meta{};
    if (read_unified_pool_meta(".pool/unified.meta", &uni_meta)) {
        struct stat st{};
        if (stat(".pool/pool_unified.bin", &st) != 0) {
            fprintf(stderr, "Unified pool metadata exists but .pool/pool_unified.bin is missing\n");
            return -1;
        }
        *ind_l = uni_meta.index_l;
        *ind_r = uni_meta.index_r;
        hash = uni_meta.basis_hash;
        return 0;
    }

    char dirname[256];
    snprintf(dirname, sizeof(dirname), ".pool/%s", hw::ssd_name(0));

    char metadata[12];
    char filename[256] = {};

    if (_file_chunk000000(filename, dirname) == -1) {
        return -1;
    }

    if (filename[0] == '\0') {
        for (int i = 0; i < hw::ssd_num; i++) {
            snprintf(dirname, sizeof(dirname), ".pool/%s", hw::ssd_name(i));
            if (_dir_empty(dirname) != 1) {
                printf("%s not clean but file for chunk 000000 not found?\n", dirname);
                return -1;
            }
        }
        return 0;
    }

    // Read metadata
    char filepath[512];
    snprintf(filepath, sizeof(filepath), "%s/%s", dirname, filename);
    FILE *fp = fopen(filepath, "rb");
    if (!fp) {
        fprintf(stderr, "Cannot open file %s\n", filepath);
        return -1;
    }

    size_t bytes_read = fread(metadata, 1, 12, fp);
    fclose(fp);

    if (bytes_read != 12) {
        fprintf(stderr, "Failed to read 12 bytes from chunk 000000\n");
        return -1;
    }

    uint8_t read_l = *((uint8_t *)(&metadata[10]));
    uint8_t read_r = *((uint8_t *)(&metadata[11]));
    hash = *((uint64_t *)(&metadata[2]));

    *ind_l = read_l;
    *ind_r = read_r;

    return 0;
}

int task_config_t::run() {
    if (mpi_sieve_active() && (task == task_bkz || task == task_local_pump))
        return mpi_bkz_run(this);
    const char *dir_list[] = {".bucket", ".sol", ".uid", ".pool"};
    const bool resume_pump_pool = getenv("HD_PUMP_RESUME_CSD") != NULL &&
        (task == task_bkz || (task == task_local_pump && ind_l == 0));

    for (int i = 0; i < ((task == task_local_pump || task == task_bkz) ? 4 : 
                  (task == task_final_sieve || task == task_dual_hash) ? 3 : 0); i++) {
        for (int j = 0; j < hw::ssd_num; j++) {
            if (i == 3 && resume_pump_pool) continue;
            char dirname[256];
            snprintf(dirname, sizeof(dirname), "%s/%s", dir_list[i], hw::ssd_name(j));
            if (_dir_empty(dirname) != 1) {
                printf("%s not clean, clean it before start\n", dirname);
                return -1;
            }
        }
    }

    if (task == task_final_sieve) {
        return _run_final_sieve();
    } else if (task == task_local_pump) {
        return _run_local_pump();
    } else if (task == task_dual_hash) {
        return _run_dual_hash();
    } else if (task == task_bkz) {
        return _run_bkz();
    } else {
        printf("Invalid task %d, nothing done\n", task);
    }
    return -1;
}

int task_config_t::_run_final_sieve() {
    Lattice_QP L(this->basis_file);
    if (!L.NumRows()) {
        printf("[Error] basis load fail, nothing done\n");
        return -1;
    }

    if (target_sieving_dim == val_not_assigned) {
        target_sieving_dim = 176;
    }

    if (min_lifting_dim == val_not_assigned) {
        min_lifting_dim = 176;
    }
    if (target_sieving_dim > Pool_hd_t::host_vec_nbytes) {
        printf("[Error] target sieving dimension %ld exceeds this build's host-cache limit %ld\n",
               target_sieving_dim, Pool_hd_t::host_vec_nbytes);
        return -1;
    }

    int real_ind_l = -1, real_ind_r = -1;
    uint64_t real_hash = 0;
    if (_get_real_context(&real_ind_l, &real_ind_r, real_hash) == -1) {
        printf("[Error] wrong pool format? nothing done\n");
        return -1;
    }

    int need_sample = 0;

    if (real_ind_l == -1 && real_ind_r == -1) {
        if (current_sieving_dim == val_not_assigned) {
            current_sieving_dim = default_final_sieve_ssd;
            need_sample = 1;
        } else {
            printf("[Error] sieving context not detected but current sieving dimenson specified\n");
            return -1;
        }
    } else {
        if (real_ind_r != L.NumRows()) {
            printf("[Error] sieving context [%d, %d] but lattice dim %ld?", real_ind_l, real_ind_r, L.NumRows());
            return -1;
        }
        if (current_sieving_dim == val_not_assigned) current_sieving_dim = real_ind_r - real_ind_l;
        else {
            if (current_sieving_dim != real_ind_r - real_ind_l) {
                printf("[Error] sieving context [%d, %d] detected but current sieving dimenson specified %ld\n", real_ind_l, real_ind_r, current_sieving_dim);
                return -1;
            }
        }
    }

    Pool_hd_t pool(&L);
    if (pool.set_sieving_context(L.NumRows() - current_sieving_dim, L.NumRows())) return -1;
    pool.set_boost_depth(0);

    pool.set_num_threads(configured_pool_threads());

    if (need_sample) {
        const long target_pool_size = 3.2 * pow(4./3., pool.CSD * .5) - 5;
        pool.sampling(target_pool_size);
        if (mpi_sieve_partition_pool(&pool, target_pool_size)) return -1;
    } else {
        if (real_hash) pool.basis_hash = real_hash;
        pool.pwc_manager->set_pool(&pool);
        pool.load(3);
    }

    const char *skip_chk = getenv("HD_SKIP_LOAD_CHECK");
    if ((skip_chk && atoi(skip_chk) != 0) ||
        (!need_sample && pool.pwc_manager->is_unified_flat() && getenv("HD_RESUME_COMPLETED_CSD"))) {
        fprintf(stderr, "[load] skipping redundant pool.check() (%s)\n",
                (skip_chk && atoi(skip_chk) != 0) ? "HD_SKIP_LOAD_CHECK=1" : "unified-load resume");
    } else {
        pool.check(3);
    }
    if (mpi_sieve_prepare_working_pool(&pool)) return -1;
    mpi_sieve_report_dimension(&pool, "pool_ready");
    report_host_memory("pool_ready", pool.CSD);
    report_cache_memory("pool_ready", &pool);

    // LATEST denotes a fully completed CSD.  Continue at the next dimension
    // instead of repeating the expensive sieve that produced the checkpoint.
    if (mpi_sieve_resumed_csd() >= 0) {
        if (mpi_sieve_resumed_csd() != pool.CSD) {
            printf("[Error] MPI checkpoint says completed CSD %d, loaded pool has CSD %ld\n",
                   mpi_sieve_resumed_csd(), pool.CSD);
            return -1;
        }
        if (pool.CSD >= target_sieving_dim) return 0;
        if (pool.extend_left()) return -1;
        // Extending the coordinate window does not change a lattice vector's
        // UID.  Checkpoint pools are already owner-partitioned, so moving every
        // vector again would only add network traffic.
        report_host_memory("resume_extend_done", pool.CSD);
    }
    // A non-MPI stage can explicitly mark a fully sieved, force-flushed pool.
    // This is only used after a prior job completed successfully; a pool from
    // an interrupted dimension must never take this shortcut.
    const char *completed_csd = getenv("HD_RESUME_COMPLETED_CSD");
    if (!mpi_sieve_active() && completed_csd) {
        if (atol(completed_csd) != pool.CSD) {
            printf("[Error] completed CSD %s does not match loaded CSD %ld\n",
                   completed_csd, pool.CSD);
            return -1;
        }
        printf("[sieve-resume] skipping completed CSD %ld\n", pool.CSD);
        fflush(stdout);
        if (pool.CSD >= target_sieving_dim) return 0;
        if (pool.extend_left()) return -1;
        report_host_memory("resume_extend_done", pool.CSD);
    }

    for (;;) {
        // Extension workers have joined. The sieve uses separate GPU buffers;
        // releasing pool staging frees HBM for BWC/reducers on 40 GiB A100s.
        {
            const char *rel_env = getenv("HD_RELEASE_POOL_STAGING");
            const bool release_staging = rel_env ? (atoi(rel_env) != 0)
                                                 : (HD_A100X2_1TB_CACHE_PROFILE != 0);
            if (release_staging) _destroy_pool_hd_device_buffers();
        }
        report_host_memory("sieve_start", pool.CSD);
        report_cache_memory("sieve_start", &pool);
        int ret = _sieve(&pool);
        report_host_memory("sieve_end", pool.CSD);
        report_cache_memory("sieve_end", &pool);
        if (mpi_sieve_should_stop()) {
            return -1;
        }
        // Preserve completed non-MPI dimensions before the next extension.
        // In particular, a separate CSD-144 job may safely start at CSD 143.
        if (!mpi_sieve_active() && pool.store(true)) return -1;
        if (ret == 1) {
            break;
        }
        if (mpi_sieve_active()) {
            const long target_pool_size =
                3.2 * pow(4. / 3., pool.CSD * .5) - 5;
            if (mpi_sieve_prune_pool(&pool, target_pool_size)) return -1;
        }
        if (pool.CSD == 100) {
            if (pool.check_dim_lose() == -1) {
                printf("[Error] sieve stuck at dimension 100, aborted\n");
                fflush(stdout);
                return -1;
            }
        }
        if (pool.CSD >= min_lifting_dim) pool.show_min_lift(pool.index_l <= 40 ? 0 : pool.index_l - 40);
        if (mpi_sieve_checkpoint(&pool)) return -1;
        // HD_MEASURE_UT: report UidTable footprint vs pool size (item-3 payoff sizing)
        if (getenv("HD_MEASURE_UT")) {
            long nv = pool.pwc_manager->num_vec();
            uint64_t ut = pool.uid_table->footprint();
            printf("[UT] CSD %ld: pool_vec %ld, uidtable %.3f GB (%.1f B/vec), pool_field_u %.3f GB\n",
                   pool.CSD, nv, ut / 1e9, nv > 0 ? (double)ut / nv : 0.0, nv * 8.0 / 1e9);
            fflush(stdout);
        }
        // HD_DH_CSD: also run the dual-hash lift once CSD >= this (env, default
        // off). Stronger than the Babai min_lift; pays only when a deep sieving
        // dim costs more than one dh pass (large n). Same lift target as
        // show_min_lift above.
        {
            const char *e_dh = getenv("HD_DH_CSD");
            if (e_dh && pool.CSD >= atol(e_dh)) {
                const char *e_eta = getenv("HD_DH_ETA");
                const char *e_mt  = getenv("HD_DH_MAXTIME");
                long dh_pos = -1;
                pool.dh_insert(pool.index_l <= 40 ? 0 : pool.index_l - 40,
                               e_eta ? atof(e_eta) : 1.2,
                               e_mt ? atof(e_mt) : 0.0, &dh_pos);
            }
        }
        if (pool.CSD < target_sieving_dim) {
            if (pool.extend_left()) return -1;
            report_host_memory("extend_done", pool.CSD);
            report_cache_memory("extend_done", &pool);
        }
        else break;
    }

    report_host_memory("solve_done", pool.CSD);

    return 0;
}

int task_config_t::_run_local_pump() {
    hd_operation_timer pump_timer("pump_total", max_sieving_dim, ind_l, ind_r);
    Lattice_QP L(this->basis_file);
    if (!L.NumRows()) {
        printf("[Error] basis load fail, nothing done\n");
        return -1;
    }

    if (ind_l == val_not_assigned) ind_l = 0;
    if (ind_r == val_not_assigned) ind_r = L.NumRows();
    
    double start_pot = L.Pot();
    struct timeval pump_start, pump_stop;
    gettimeofday(&pump_start, NULL);
    struct timeval sieve_start, sieve_stop;
    double last_sieve_time = 0.0;

    if (ind_l < 0 || ind_r < 0 || ind_l > L.NumRows() || ind_r > L.NumRows() || ind_l >= ind_r) {
        printf("invalid sieving context [%ld, %ld)\n", ind_l, ind_r);
        return -1;
    }
    
    if (max_sieving_dim >= ind_r - ind_l) {
        max_sieving_dim = ind_r - ind_l - 1;
    }

    if (max_sieving_dim < 40) {
        printf("max sieving dimension too small(%ld), nothing done\n", max_sieving_dim);
        return -1;
    }
    if (max_sieving_dim > Pool_hd_t::host_vec_nbytes) {
        printf("[Error] max sieving dimension %ld exceeds this build's host-cache limit %ld\n",
               max_sieving_dim, Pool_hd_t::host_vec_nbytes);
        return -1;
    }

    if (start_sieving_dim > max_sieving_dim) start_sieving_dim = max_sieving_dim;

    if (enable_dual_hash && dual_hash_ratio == val_not_assigned) {
        dual_hash_ratio = 10 * (ind_r - ind_l - max_sieving_dim);
        if (dual_hash_ratio < 200) dual_hash_ratio = 200;
    }

    Lattice_QP *L_loc = L.b_loc_QP(ind_l, ind_r);
    char ts[256];
    _time_stamp(ts);
    char loc_basis_file[256];
    snprintf(loc_basis_file, 256, ".%s-%ld-%ld-%s", basis_file, ind_l, ind_r, ts);
    L_loc->store(loc_basis_file);
    delete L_loc;

    Lattice_QP L_locs(loc_basis_file);
    Pool_hd_t pool(&L_locs);
    bool resume_pool = false;
    const char *resume_csd_env = getenv("HD_PUMP_RESUME_CSD");
    if (resume_csd_env && ind_l == 0) {
        fprintf(stderr, "[pump-resume] begin validation requested_csd=%s time=%ld\n",
                resume_csd_env, (long)time(NULL));
        fflush(stderr);
        int saved_l = -1, saved_r = -1;
        uint64_t saved_hash = 0;
        const long expected_csd = atol(resume_csd_env);
        if (_get_real_context(&saved_l, &saved_r, saved_hash) != 0 ||
            saved_l < 0 || saved_r != L_locs.NumRows() ||
            saved_r - saved_l != expected_csd || expected_csd > max_sieving_dim ||
            !saved_hash) {
            printf("[Error] saved pump pool does not match the requested resume CSD %ld\n", expected_csd);
            return -1;
        }
        if (pool.set_sieving_context(saved_l, saved_r)) return -1;
        pool.set_boost_depth(0);
        pool.set_num_threads(configured_pool_threads());
        if (pool.basis_hash != saved_hash) {
            printf("[Error] saved pump pool basis hash does not match the input basis\n");
            return -1;
        }
        pool.pwc_manager->set_pool(&pool);
        fprintf(stderr, "[pump-resume] load begin csd=%ld hash=%lx time=%ld\n",
                pool.CSD, (unsigned long)saved_hash, (long)time(NULL));
        fflush(stderr);
        if (pool.load(3)) return -1;
        fprintf(stderr, "[pump-resume] load complete chunks=%ld vectors=%ld time=%ld\n",
                pool.pwc_manager->num_chunks(), pool.pwc_manager->num_vec(), (long)time(NULL));
        fflush(stderr);
        if (pool.check(3)) return -1;
        fprintf(stderr, "[pump-resume] check complete time=%ld\n", (long)time(NULL));
        fflush(stderr);
        printf("[pump] resumed saved pool at CSD %ld\n", pool.CSD);
        fflush(stdout);
        resume_pool = true;
    } else {
        if (pool.set_sieving_context(L_locs.NumRows() - start_sieving_dim, L_locs.NumRows())) return -1;
        pool.set_boost_depth(0);
        pool.set_num_threads(configured_pool_threads());
        hd_timed("sampling", pool.CSD, ind_l, ind_r, "up", [&] { return pool.sampling(BGJ1_SIZE_RATIO * pow(4./3., pool.CSD * .5) - 5); });
    }

    // store() checkpoints after a completed sieve at its recorded CSD.  On
    // recovery continue with the next dimension, not a duplicate sieve.
    const bool sieve_needed = !resume_pool || pool.CSD < max_sieving_dim;
    if (resume_pool && sieve_needed) {
        if (hd_timed("extend_left", pool.CSD, ind_l, ind_r, "up", [&] { return pool.extend_left(); })) return -1;
    }
    while (sieve_needed && pool.CSD <= max_sieving_dim) {
        gettimeofday(&sieve_start, NULL);
        int ret = hd_timed("sieve", pool.CSD, ind_l, ind_r, pool.down_sieve_flag ? "down" : "up", [&] { return _sieve(&pool); });
        gettimeofday(&sieve_stop, NULL);

        last_sieve_time += (sieve_stop.tv_sec - sieve_start.tv_sec) + (sieve_stop.tv_usec - sieve_start.tv_usec) * 1e-6;
        {
            if ((ret == -1 && pool.CSD < 80) || pool.CSD == 80) {
                if (pool.check_dim_lose() == -1) {
                    printf("sieve stuck, aborted\n");
                    fflush(stdout);
                    return -1;
                }
            }
            hd_timed("checkpoint", pool.CSD, ind_l, ind_r, "up", [&] { return pool.store(pool.CSD == max_sieving_dim); });
            if (pool.CSD < max_sieving_dim) {
                if (hd_timed("extend_left", pool.CSD, ind_l, ind_r, "up", [&] { return pool.extend_left(); })) return -1;
                last_sieve_time = 0.0;
            }
            else break;
        }
    }

    if (const char *validate = getenv("HD_PUMP_VALIDATE_POOL")) {
        if (atoi(validate) && hd_timed("pool_check", pool.CSD, ind_l, ind_r, "up",
                                      [&] { return pool.check(1); })) return -1;
    }

    pool.down_sieve_flag = 1;

    long down_max_ind = 0;
    if (!is_last_pump) {
        if (const char *env = getenv("HD_BKZ_DOWN_MAX_IND")) {
            down_max_ind = atol(env);
        } else if (const char *env = getenv("HD_BKZ_DOWN_EXTRA_IND")) {
            long extra = atol(env);
            if (extra >= 0 && pump_jump_step > 0) {
                down_max_ind = pump_jump_step + extra;
            }
        }
    }
    long dh_max_ind = 0;
    if (const char *env = getenv("HD_BKZ_DH_MAX_IND")) {
        dh_max_ind = atol(env);
    }
    long dh_min_esd = 18;
    if (const char *env = getenv("HD_BKZ_DH_MIN_ESD")) {
        dh_min_esd = atol(env);
    }

    int ind = 0;
    while (pool.CSD >= 60) {
        long pos = -1;
        const long dh_esd_here = pool.index_l - ind;
        const bool use_dh_here = enable_dual_hash &&
                                 (dh_max_ind <= 0 || ind < dh_max_ind) &&
                                 (dh_min_esd <= 0 || dh_esd_here >= dh_min_esd) &&
                                 (dh_esd_here <= boost_data_t::max_boost_dim);
        if (use_dh_here) {
            double dh_expect_time = enable_down_sieve ? (last_sieve_time * dual_hash_ratio * 1e-3) : 
                                                        (pow(10.0, pool.CSD * 0.1 - 11.4) * (pool.index_l - ind) / 32.0);
            printf("[pump-down] begin dh_insert csd=%ld ind=%d target_index=%ld "
                   "ESD=%ld ratio=%ld expect_seconds=%.2f\n",
                   pool.CSD, ind, dh_esd_here, pool.ESD,
                   dual_hash_ratio, dh_expect_time);
            fflush(stdout);
            hd_timed("dh_insert", pool.CSD, ind_l, ind_r, "down", [&] { return pool.dh_insert(ind++, 1.2, dh_expect_time, &pos); });
            printf("[pump-down] end dh_insert csd=%ld next_ind=%d pos=%ld\n",
                   pool.CSD, ind, pos);
            fflush(stdout);
            last_sieve_time = 0.0;
        } else hd_timed("insert", pool.CSD, ind_l, ind_r, "down", [&] { return pool.insert(ind++, 1.2, &pos); });
        hd_timed("basis_checkpoint", pool.CSD, ind_l, ind_r, "down", [&] { return L_locs.store(".bkz.tmp_basis"); });
        if (ind <= pos) ind = pos + 1;
        if (ind >= pool.index_l) ind = pool.index_l - 1;
        if (down_max_ind > 0 && ind >= down_max_ind) {
            printf("[pump-down] early stop ind=%d >= down_max_ind=%ld "
                   "(csd=%ld, ind_l=%ld, ind_r=%ld)\n",
                   ind, down_max_ind, pool.CSD, ind_l, ind_r);
            fflush(stdout);
            break;
        }
        hd_timed("shrink", pool.CSD, ind_l, ind_r, "down", [&] { return pool.shrink(BGJ4_SIZE_RATIO * pow(4./3., pool.CSD * .5) - 5); });

        if (pool.pwc_manager->num_vec() < 0.7 * (BGJ4_SIZE_RATIO * pow(4./3., pool.CSD * .5) - 5)) {
            break;
        }

        if (!enable_down_sieve) {
            if (ind > 10) break;
            continue;
        }

        for (;;) {
            gettimeofday(&sieve_start, NULL);
            int ret = hd_timed("sieve", pool.CSD, ind_l, ind_r, pool.down_sieve_flag ? "down" : "up", [&] { return _sieve(&pool); });
            gettimeofday(&sieve_stop, NULL);
            last_sieve_time += (sieve_stop.tv_sec - sieve_start.tv_sec) + (sieve_stop.tv_usec - sieve_start.tv_usec) * 1e-6;
            break;
        }
    }

    _sync_basis(&L_locs, basis_file, ind_l, ind_r);
    if (L_locs.NumRows() < 90) L_locs.LLL_DEEP_QP(0.99);

    L.trans_to(ind_l, ind_r, &L_locs);
    L.compute_gso_QP();
    L.size_reduce();
    /// L.LLL_QP();
    L.compute_gso_QP();
    gettimeofday(&pump_stop, NULL);
    double pump_time = (pump_stop.tv_sec - pump_start.tv_sec) + (pump_stop.tv_usec - pump_start.tv_usec) * 1e-6;
    double d_pot = L.Pot() - start_pot;
    printf("pump time = %.2fs, dPot = %.2f\n", pump_time, -d_pot);
    L.show_dist_vec();

    L.store(output_file);

    return 0;
}

int task_config_t::_run_dual_hash() {
    Lattice_QP L(this->basis_file);
    if (!L.NumRows()) {
        printf("[Error] basis load fail, nothing done\n");
        return -1;
    }

    int real_ind_l = -1, real_ind_r = -1;
    uint64_t real_hash = 0;
    if (_get_real_context(&real_ind_l, &real_ind_r, real_hash) == -1) {
        printf("[Error] wrong pool format? nothing done\n");
        return -1;
    }

    if (real_ind_l == -1 && real_ind_r == -1) {
        printf("[Error] sieving context not detected for dual hash\n");
        return -1;
    }

    if (real_ind_r != L.NumRows()) {
        printf("[Error] sieving context [%d, %d] but lattice dim %ld?", real_ind_l, real_ind_r, L.NumRows());
        return -1;
    }

    if (target_position == val_not_assigned) target_position = real_ind_l < 40 ? 0 : real_ind_l - 40;
    if (target_position < 0 || target_position >= real_ind_l) {
        printf("[Error] invalid target position %ld\n", target_position);
        return -1;
    }

    Pool_hd_t pool(&L);
    if (read_unified_pool_meta(".pool/unified.meta", nullptr)) {
        pool.pwc_manager->set_unified_read_only(true);
    }
    if (pool.set_sieving_context(real_ind_l, real_ind_r)) return -1;
    pool.set_boost_depth(0);

    pool.set_num_threads(configured_pool_threads());

    if (real_hash) {
        pool.basis_hash = real_hash;
        pool.pwc_manager->set_pool(&pool);
    }

    pool.load(3);

    const char *skip_chk = getenv("HD_SKIP_LOAD_CHECK");
    if ((skip_chk && atoi(skip_chk) != 0) || pool.pwc_manager->is_unified_flat()) {
        fprintf(stderr, "[load] skipping redundant pool.check() (%s)\n",
                (skip_chk && atoi(skip_chk) != 0) ? "HD_SKIP_LOAD_CHECK=1" : "unified-load dh");
    } else {
        pool.check(3);
    }

    const char *replay_insert = getenv("HD_DH_REPLAY_INSERT");
    if (replay_insert && atoi(replay_insert) != 0) {
        const char *max_time_env = getenv("HD_DH_REPLAY_MAXTIME");
        double max_time = max_time_env ? atof(max_time_env) : 0.0;
        long pos = -1;
        printf("[dh-replay] begin dh_insert csd=%ld target_index=%ld max_time=%.2f\n",
               pool.CSD, target_position, max_time);
        fflush(stdout);
        int result = pool.dh_insert(target_position, 1.2, max_time, &pos);
        printf("[dh-replay] end dh_insert result=%d pos=%ld\n", result, pos);
        fflush(stdout);
        return result == -2 ? -1 : 0;
    }

    const char *max_time_env = getenv("HD_DH_MAXTIME");
    double max_time = max_time_env ? atof(max_time_env) : 0.0;
    pool.dh_final(target_position, 1.2, max_time);

    return 0;
}

int task_config_t::_run_bkz() {
    Lattice_QP L(this->basis_file);
    if (!L.NumRows()) {
        printf("[Error] basis load fail, nothing done\n");
        return -1;
    }

    if (bkz_dual_hash_ratio == 0) bkz_enable_dual_hash = 0;
    if (bkz_stop_index != val_not_assigned &&
        (bkz_stop_index <= bkz_start_index || bkz_stop_index > L.NumRows())) {
        printf("[Error] BKZ stop index %ld must be in (%ld, %ld]\n",
               bkz_stop_index, bkz_start_index, L.NumRows());
        return -1;
    }

    long block_size = bkz_dim_for_free + bkz_sieving_dim;

    for (long index = bkz_start_index; index < L.NumRows(); index += bkz_jump_step) {
        char curr_basis_name[256];
        char next_basis_name[256];
        snprintf(curr_basis_name, 256, ".%s_%ld", basis_file, index);
        snprintf(next_basis_name, 256, ".%s_%ld", basis_file, index + bkz_jump_step);
        
        if (index == bkz_start_index) L.store(curr_basis_name);

        int last_pump = index + bkz_sieving_dim + 2 >= L.NumRows();
        
        task_config_t pump_task;
        pump_task.task = task_local_pump;
        memcpy(pump_task.basis_file, curr_basis_name, 256);
        memcpy(pump_task.output_file, next_basis_name, 256);
        pump_task.ind_l = index;
        pump_task.ind_r = (index + block_size) > L.NumRows() ? L.NumRows() : (index + block_size);
        pump_task.start_sieving_dim = default_bkz_sieve_ssd < bkz_sieving_dim ? 
                                      default_bkz_sieve_ssd : bkz_sieving_dim;
        pump_task.max_sieving_dim = bkz_sieving_dim;
        pump_task.enable_dual_hash = bkz_enable_dual_hash;
        pump_task.dual_hash_ratio = bkz_dual_hash_ratio;
        const bool is_final_bkz_pump =
            last_pump || (bkz_stop_index != val_not_assigned &&
                          index + bkz_jump_step >= bkz_stop_index);
        pump_task.enable_down_sieve = 1;
        pump_task.is_last_pump = is_final_bkz_pump ? 1 : 0;
        pump_task.pump_jump_step = bkz_jump_step;
        if (pump_task.run() != 0) return -1;
        for (int i = 0; i < hw::ssd_num; i++) {
            char cmd[256];
            snprintf(cmd, 256, "find \".pool/%s/\" -name \".*_*\" -type f -delete 2>/dev/null", hw::ssd_name(i));
            system(cmd);
        }

        if (is_final_bkz_pump) {
            if (rename(next_basis_name, output_file) != 0) {
                perror("BKZ output rename failed");
                return -1;
            }
            break;
        }
    }

    return 0;
}
