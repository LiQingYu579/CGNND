#include "csv_export.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <algorithm> // for std::replace_if
#include <functional> // for std::hash (如果需要哈希)
#include <iomanip>    // for std::setw, std::setfill
#include <sstream>   // for std::ostringstream

namespace fs = std::filesystem;

// 辅助函数：对 CSV 字段内容进行转义 (保持不变)
std::string escape_csv_field(const std::string& field_content) {
    std::string escaped = field_content;
    size_t pos = 0;
    while ((pos = escaped.find('"', pos)) != std::string::npos) {
        escaped.replace(pos, 1, "\"\"");
        pos += 2;
    }
    if (escaped.find(',') != std::string::npos ||
        escaped.find('\n') != std::string::npos ||
        escaped.find('\r') != std::string::npos ||
        escaped.find('"') != std::string::npos ) { // Check original for quotes
        escaped = "\"" + escaped + "\"";
    }
    return escaped;
}

std::string sanitize_filename_component(std::string name, size_t max_len = 100) {
    // 1. 替换非法字符
    // Windows 不允许: < > : " / \ | ? *
    // Linux/macOS 不允许: / (nul byte 也是，但通常不会在 std::string 中出现)
    // 为了跨平台，我们替换一组常见的非法字符
    std::replace_if(name.begin(), name.end(), [](char c) {
        return std::string("<>:\"/\\|?*").find(c) != std::string::npos;
    }, '_');

    // 2. 处理过长文件名 (简单截断，可以做得更智能)
    if (name.length() > max_len) {
        // 保留开头和结尾，中间用哈希的简短表示
        // 或者直接截断，但可能导致冲突
        // 一个更简单的方法是直接截断，但可能会丢失唯一性
        // name = name.substr(0, max_len);

        // 稍微复杂一点的截断：保留开头和结尾，中间加哈希
        // (哈希不是为了安全，只是为了在截断时增加一点唯一性)
        if (max_len > 20) { // 确保有足够空间放开头、结尾和哈希
            std::hash<std::string> hasher;
            std::size_t h = hasher(name);
            std::ostringstream oss;
            oss << std::hex << std::setw(8) << std::setfill('0') << (h % 0xFFFFFFFF); // 取哈希的一部分转为16进制

            size_t prefix_len = (max_len - oss.str().length() - 2) / 2; // -2 for "__"
            size_t suffix_len = max_len - prefix_len - oss.str().length() - 2;
            if (prefix_len > 0 && suffix_len > 0) {
                 name = name.substr(0, prefix_len) + "__" + oss.str() + "__" + name.substr(name.length() - suffix_len);
            } else { // 如果 max_len 太小，就直接截断
                name = name.substr(0, max_len);
            }
        } else {
             name = name.substr(0, max_len);
        }
    }
    return name;
}
// 辅助函数：根据边label推断边类型 (保持不变)
int get_edge_type_from_label(const std::string& label) {
    if (label == "contains") return 0;
    if (label == "data_dep") return 1;
    if (label == "control_flow") return 2;
    // "call" 边在这里不处理，因为我们导出的是函数内部的 CPG
    // 如果您想在文件级别导出调用图的 edges.csv，那是另一个逻辑
    return -1;
}

// 新的函数签名，接受 IRFileGraph 的 map
void export_file_graphs_to_csv(const std::unordered_map<std::string, IRFileGraph>& file_graph_map, const std::string& base_output_dir) {
    for (const auto& [file_path_key, file_graph] : file_graph_map) {
// 使用 file_graph.problem_id 来创建第一级子目录
        fs::path problem_dir = fs::path(base_output_dir) / file_graph.problem_id;
        fs::create_directories(problem_dir); // 创建问题文件夹

        // 使用 .ll 文件的文件名 (不含路径) 作为第二级子目录
        std::string ll_filename = fs::path(file_graph.file_path).filename().string();
        fs::path file_specific_ll_dir = problem_dir / ll_filename;
        // fs::create_directories(file_specific_ll_dir); // 这个目录将包含函数子目录和调用边csv

        std::cout << "[Export File] Processing file: " << file_graph.file_path
                  << " (Problem: " << file_graph.problem_id << ")" << std::endl;

        // 遍历该文件中的所有函数图
        for (const auto& [func_name, graph] : file_graph.function_graphs) {
            std::string sanitized_func_name = sanitize_filename_component(func_name); // <--- 清理函数名
            fs::path func_specific_dir = file_specific_ll_dir / sanitized_func_name; // 使用清理后的名称
            try {
                fs::create_directories(func_specific_dir);
            } catch (const fs::filesystem_error& e) {
                std::cerr << "Error creating function directory '" << func_specific_dir << "': " << e.what()
                        << " (Original func_name: " << func_name << ")" << std::endl;
                continue; // 跳过这个函数
            }

            // --- 写 nodes.csv ---
            std::ofstream nodes_file(func_specific_dir / "nodes.csv");
            if (!nodes_file.is_open()) {
                std::cerr << "Error: Could not open nodes.csv for writing in " << func_specific_dir << std::endl;
                continue;
            }

            std::vector<std::string> node_header_cols = {
                "id", "node_type_str", "statement",
                NodeAttributes::Opcode, NodeAttributes::LlvmType, NodeAttributes::Value,
                NodeAttributes::Name, NodeAttributes::ArgNo, NodeAttributes::InstructionCount,
                NodeAttributes::RawText, NodeAttributes::ProcessedText
                // ... 您定义的其他 NodeAttributes 键
            };

            for (size_t i = 0; i < node_header_cols.size(); ++i) {
                nodes_file << node_header_cols[i] << (i == node_header_cols.size() - 1 ? "" : ",");
            }
            nodes_file << "\n";

            for (const auto& [node_id, node] : graph.node_map) {
                std::vector<std::string> row_values;
                row_values.push_back(node.id);
                row_values.push_back(node.type);
                row_values.push_back(node.statement);

                for (size_t i = 3; i < node_header_cols.size(); ++i) {
                    const std::string& attr_key = node_header_cols[i];
                    if (node.attributes.count(attr_key)) {
                        row_values.push_back(node.attributes.at(attr_key));
                    } else {
                        row_values.push_back("");
                    }
                }
                for (size_t i = 0; i < row_values.size(); ++i) {
                    nodes_file << escape_csv_field(row_values[i]) << (i == row_values.size() - 1 ? "" : ",");
                }
                nodes_file << "\n";
            }
            nodes_file.close();

            // --- 写 edges.csv ---
            std::ofstream edges_file(func_specific_dir / "edges.csv");
            if (!edges_file.is_open()) {
                std::cerr << "Error: Could not open edges.csv for writing in " << func_specific_dir << std::endl;
                continue;
            }
            edges_file << "src_id,dst_id,edge_type\n";

            for (const auto& edge_tuple : graph.edges) {
                const std::string& src = std::get<0>(edge_tuple);
                const std::string& dst = std::get<1>(edge_tuple);
                const std::string& label = std::get<2>(edge_tuple);
                int edge_type = get_edge_type_from_label(label);
                if (edge_type == 0 || edge_type == 1 || edge_type == 2) { // 函数内部边
                    edges_file << escape_csv_field(src) << ","
                               << escape_csv_field(dst) << ","
                               << edge_type << "\n";
                }
            }
            edges_file.close();
            std::cout << "  [Export Func] Exported CPG for function: " << func_name << " to " << func_specific_dir << std::endl;
        } // 结束函数遍历

        // (可选) 导出文件级的函数调用图 (FCG) 的边
        if (!file_graph.inter_func_edges.empty()) {
            fs::create_directories(file_specific_ll_dir);
            std::ofstream fcg_edges_file(file_specific_ll_dir / "function_call_edges.csv");
             if (!fcg_edges_file.is_open()) {
                std::cerr << "Error: Could not open function_call_edges.csv for writing in " << file_specific_ll_dir << std::endl;
            } else {
                fcg_edges_file << "caller_func_name,callee_func_name,edge_label\n"; // 表头
                for (const auto& edge_tuple : file_graph.inter_func_edges) {
                    const std::string& caller = std::get<0>(edge_tuple);
                    const std::string& callee = std::get<1>(edge_tuple);
                    const std::string& label = std::get<2>(edge_tuple); // 应该是 "call"
                    fcg_edges_file << escape_csv_field(caller) << ","
                                   << escape_csv_field(callee) << ","
                                   << escape_csv_field(label) << "\n";
                }
                fcg_edges_file.close();
                std::cout << "  [Export FCG] Exported function call graph edges for file: "
                      << file_graph.file_path << " to " << file_specific_ll_dir << std::endl;
            }
        }
    } // 结束文件遍历
}