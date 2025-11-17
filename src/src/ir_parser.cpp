#include "ir_parser.hpp"
#include <filesystem>
#include <llvm/Support/SourceMgr.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/IR/Module.h>
#include <iostream>


/**
 * @brief 读取IR返回 IRFunction列表
 *  -使用 LLVM 的 parseIRFile 读取 .ll 文件为 llvm::Module
 *  -遍历 module->functions()，构造自定义 IRFunction 对象
 *  -提取每个函数下的 BasicBlock 指针列表
 * 
 * @param file_path 是.ll文件(LLVM IR FILE)
 * @return 返回一个IRFunction列表，每个对应.ll文件中一个函数定义
 */
std::optional<IRModuleUnit> parse_ir_file(const std::string& file_path,const std::string& problem_id_str) {
    auto context = std::make_shared<llvm::LLVMContext>();
    llvm::SMDiagnostic err;
    auto module = llvm::parseIRFile(file_path, err, *context);

    if (!module) {
        err.print("parse_ir_file", llvm::errs());
        return std::nullopt;
    }

    std::vector<IRFunction> funcs;
    for (auto& func : module->functions()) {
        if (!func.isDeclaration() && !func.empty()) {
            IRFunction f;
            f.name = func.getName().str();
            f.llvm_func = &func;
            for (auto& bb : func) {
                f.basic_blocks.push_back(&bb);
            }
            funcs.push_back(std::move(f));
        }
    }

    return IRModuleUnit{
        .file_path = file_path,
        .problem_id = problem_id_str,
        .context = context,
        .module = std::shared_ptr<llvm::Module>(std::move(module)),
        .functions = std::move(funcs),
    };
}

/**
 * @brief 遍历文件夹，递归查找.ll文件
 *  -对每个文件调用 parse_ir_file，合并结果
 * 
 * @param dir_path 目录路径，递归处理该路径下的所有IR文件
 * @return 返回目录路径下的所有IRFunction列表
 */
std::pair<std::vector<IRModuleUnit>, std::vector<IRFunction>>
extract_ir_modules_from_dir(const std::string& ojclone_root_dir) {
    std::vector<IRModuleUnit> modules;
    std::vector<IRFunction> all_funcs;
    for (const auto& problem_entry : std::filesystem::directory_iterator(ojclone_root_dir)) {
        if (problem_entry.is_directory()) {
            std::string problem_id_str = problem_entry.path().filename().string(); // 获取问题文件夹名

            // 在该问题文件夹内递归查找 .ll 文件
            for (const auto& ll_entry : std::filesystem::recursive_directory_iterator(problem_entry.path())) {
                if (ll_entry.path().extension() == ".ll") {
                    // 调用 parse_ir_file，并传递 problem_id_str
                    auto result = parse_ir_file(ll_entry.path().string(), problem_id_str); 
                    if (result) {
                        all_funcs.insert(all_funcs.end(), result->functions.begin(), result->functions.end());
                        modules.push_back(std::move(*result));
                    }
                }
            }
        }
    }
    return {modules, all_funcs};
}