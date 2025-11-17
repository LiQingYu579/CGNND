#include "ir_parser.hpp"
#include "cpg_builder.hpp"
#include "statistics.hpp"
#include "dot_export.hpp"
#include "csv_export.hpp"
#include <filesystem>
#include <iostream>
#include <cstdlib>
#include <cstring> // for strcmp

namespace fs = std::filesystem;

struct Config {
    std::string input;
    std::string output;
    bool statistics = false;
    bool dot = true;
    bool csv = true;
};

Config parse_args(int argc, char* argv[]) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            std::cout << "Usage: " << argv[0] << " [options]\n"
                      << "Options:\n"
                      << "  -i, --input <dir>    Input directory of LLVM IR files\n"
                      << "  -o, --output <dir>   Output directory for results\n"
                      << "  --statistics-only     Generate only statistics\n"
                      << "  --no-dot             Disable DOT/PNG output\n"
                      << "  --no-csv             Disable CSV output\n"
                      << "  -h, --help           Show this help\n";
            exit(0);
        } else if ((strcmp(argv[i], "-i") == 0 || strcmp(argv[i], "--input") == 0) && i + 1 < argc) {
            cfg.input = argv[++i];
        } else if ((strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--output") == 0) && i + 1 < argc) {
            cfg.output = argv[++i];
        } else if (strcmp(argv[i], "--statistics-only") == 0) {
            cfg.statistics = true;
            cfg.dot = cfg.csv = false;
        } else if (strcmp(argv[i], "--no-dot") == 0) {
            cfg.dot = false;
        } else if (strcmp(argv[i], "--no-csv") == 0) {
            cfg.csv = false;
        }
    }
    return cfg;
}

int main(int argc, char* argv[]) {
    Config cfg = parse_args(argc, argv);

    if (cfg.input.empty() || cfg.output.empty()) {
        std::cerr << "Error: Both --input and --output must be specified.\n";
        return 1;
    }

    // 输入目录检查
    if (!fs::exists(cfg.input) || !fs::is_directory(cfg.input)) {
        std::cerr << "Error: Input directory invalid: " << cfg.input << "\n";
        return 1;
    }

    // 创建输出目录
    fs::create_directories(cfg.output);
    auto parent_dir = fs::path(cfg.output).parent_path();
    auto data_dir = parent_dir / "data";
    fs::create_directories(data_dir);

    // 处理IR文件
    std::cout << "Start build all cpgs: cfg.input:" << cfg.input << "\n";
    auto [modules, all_funcs] = extract_ir_modules_from_dir(cfg.input);
    auto graph_map = build_all_file_cpgs(modules);

    // // 统计信息
    // if (cfg.statistics) {
    //     print_all_statistics(graph_map);
    // }

    // 生成DOT和PNG
    if (cfg.dot) {
        std::cout<<"[IN main]"<<std::endl;
        export_allG_to_dot(graph_map,cfg.output);
    }

    // 生成CSV
    if (cfg.csv) {
        export_file_graphs_to_csv(graph_map, data_dir.string());
    }

    std::cout << "Output saved to: " << fs::absolute(cfg.output) << "\n";
    return 0;
}