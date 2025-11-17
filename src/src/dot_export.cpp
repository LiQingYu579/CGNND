#include "dot_export.hpp"
#include <fstream>
#include <iostream>
#include <filesystem>

void export_graph_to_dot(const IRGraph& graph, const std::string& filepath) {
    std::ofstream out(filepath);
    if (!out.is_open()) {
        std::cerr << "Failed to open file: " << filepath << std::endl;
        return;
    }

    out << "digraph " << graph.func_name << " {\n";

    // 输出节点
    for (const auto& [id, node] : graph.node_map) {
        out << "  \"" << id << "\";\n";
    }

    // 输出边
    for (const auto& [src, dst, label] : graph.edges) {
        out << "  \"" << src << "\" -> \"" << dst << "\" [label=\"" << label << "\"];\n";
    }

    out << "}\n";
    out.close();

    std::cout << "Graph exported to " << filepath << std::endl;
}
/**
 * @brief 解析graph_map 并 输出至root_path路径下
 *  - 遍历 graph_map,在root_path下创建以文件名命名的子目录
 *  - 遍历 IRFileGraph中的function_graphs,以函数为单位在对应文件目录下输出dot,png文件
 * 
 * @param graph_map,root_path 文件名-文件图映射map,输出目录（root）
 * @return void
 */
void export_allG_to_dot(const std::unordered_map<std::string, IRFileGraph>& graph_map,const std::string& root_path){
    std::cout<<"[IN export_allG_to_dot]"<<std::endl;
    for(auto &[id,file_g] : graph_map){
        
        //解析文件目录并截取文件名进行路径拼接
        std::filesystem::path p(id);
        //std::string stem = p.stem().string(); //无扩展
        //std::string ext  = p.extension().string(); //扩展
        std::string fn = p.filename().string();
        auto file_dir = root_path +"/"+ fn;
        std::filesystem::create_directories(file_dir);
        //在当前文件名路径下输出文件所有函数的dot文件以及png文件
        for(auto &[func_id,func_G] : file_g.function_graphs){
            auto dot_path = std::filesystem::path(file_dir) / (func_id + ".dot");
            auto png_path = std::filesystem::path(file_dir) / (func_id + ".png");
            export_graph_to_dot(func_G, dot_path.string());
            
            std::string cmd = "dot -Tpng \"" + dot_path.string() + "\" -o \"" + png_path.string() + "\"";
            int ret = system(cmd.c_str());
            if (ret != 0) {
                std::cerr << "Warning: Failed to generate PNG for " << func_id << "\n";
            }
        }
    }
}