#pragma once
#include <string>
#include <vector>
#include <memory>
#include <optional>
#include <llvm/IR/Function.h>
#include <llvm/IR/BasicBlock.h>
/**
 * -LLVM IR 解析器 
 * 读取 .ll 文件并提取函数结构
*/
struct IRFunction {
    std::string name;
    std::vector<llvm::BasicBlock*> basic_blocks;
    llvm::Function* llvm_func = nullptr;
};

struct IRModuleUnit {
    std::string file_path;  // 源 .ll 文件路径
    std::string problem_id; // 所属问题
    std::shared_ptr<llvm::LLVMContext> context;
    std::shared_ptr<llvm::Module> module;
    std::vector<IRFunction> functions;  // 本模块中的所有函数
};

std::optional<IRModuleUnit> parse_ir_file(const std::string& file_path);
// 保持 context 生命周期的提取函数集合
std::pair<std::vector<IRModuleUnit>, std::vector<IRFunction>> extract_ir_modules_from_dir(const std::string& dir_path);