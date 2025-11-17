#include "cpg_builder.hpp"
#include "call_graph_builder.hpp"
#include "ir_preprocess.hpp"
#include <llvm/IR/Instructions.h>
#include <llvm/IR/GlobalVariable.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/CFG.h>
#include <iostream>
/**
 * @brief CPG构造函数，遍历单个IRFunction
 *  -遍历基本块 → 添加为图节点（类型为 BasicBlock）
 *  -遍历指令 → 添加为图节点（类型为 Instruction）
 *  -指令归属边：bb → inst 添加 contains 边
 *  -控制流边：bb → succ_bb 添加 control_flow 边
 *  -数据依赖边：val → inst 添加 data_dep 边（use-def）
 * 
 * @param func 为IRFunction结构体引用
 *  -结构体定义：
     struct IRFunction {
        std::string name;
        std::vector<llvm::BasicBlock*> basic_blocks;
        llvm::Function* llvm_func = nullptr;
    };
 * @return 一张包含 control/data 边的 IRGraph
 */
IRGraph build_full_cpg(const IRFunction& func) {
    std::cout << "llvm_func ptr = " << func.llvm_func << "; Function: " << func.name << std::endl;
    IRGraph g(func.name);

    // 预先将所有基本块作为节点添加到图中，确保它们在作为操作数被引用前已存在
    // 这样可以方便后续查找和连接
    for (auto* bb : func.basic_blocks) {
        if (!bb || bb->getParent() != func.llvm_func) {
            std::cerr << "[Warning] Invalid BasicBlock pointer or parent mismatch in function " << func.name << std::endl;
            continue;
        }
        std::string bb_id_str;
        llvm::raw_string_ostream bb_stream(bb_id_str);
        bb_stream << "bb_" << reinterpret_cast<uintptr_t>(bb);
        bb_stream.flush();

        IRNode bb_node(bb_id_str, "BasicBlock");
        bb_node.attributes[NodeAttributes::InstructionCount] = std::to_string(bb->size());
        // (可选) 添加基本块名称，如果它有的话
        if (bb->hasName()) {
            bb_node.attributes[NodeAttributes::Name] = bb->getName().str();
        }
        g.add_node_object(bb_node);
    }


    for (auto* bb : func.basic_blocks) {
        if (!bb || bb->getParent() != func.llvm_func) {
            // 应该在上面的预处理循环中已经被捕获了
            continue;
        }
        

        std::string bb_id_str; // 当前处理的基本块的 ID
        llvm::raw_string_ostream bb_id_ostream(bb_id_str);
        bb_id_ostream << "bb_" << reinterpret_cast<uintptr_t>(bb);
        bb_id_ostream.flush();

        for (auto& inst : *bb) {
            std::string inst_id_str;
            llvm::raw_string_ostream inst_id_ostream(inst_id_str);
            inst_id_ostream << "inst_" << reinterpret_cast<uintptr_t>(&inst);
            inst_id_ostream.flush();

            std::string inst_text_raw;
            llvm::raw_string_ostream inst_text_raw_stream(inst_text_raw);
            inst.print(inst_text_raw_stream);
            inst_text_raw_stream.flush(); // 确保内容写入字符串
            std::string clean_stmt = preprocess_ir_statement(inst_text_raw);

            IRNode inst_node(inst_id_str, "Instruction", clean_stmt); // statement 存 clean_stmt
            inst_node.attributes[NodeAttributes::RawText] = inst_text_raw;
            inst_node.attributes[NodeAttributes::ProcessedText] = clean_stmt;
            inst_node.attributes[NodeAttributes::Opcode] = inst.getOpcodeName();

            // 存储指令结果的 LLVM 类型 (如果指令有结果类型)
            if (!inst.getType()->isVoidTy()) {
                std::string result_type_str;
                llvm::raw_string_ostream rso_type(result_type_str);
                inst.getType()->print(rso_type);
                inst_node.attributes[NodeAttributes::LlvmType] = rso_type.str();
            }

            g.add_node_object(inst_node);
            g.add_edge(bb_id_str, inst_id_str, "contains"); // inst 属于 bb

            for (unsigned i = 0; i < inst.getNumOperands(); ++i) {
                llvm::Value* operand_val = inst.getOperand(i);
                if (!operand_val) continue;
                if (llvm::isa<llvm::BasicBlock>(operand_val)) {
                    continue; // 跳过作为操作数的基本块标签
                }

                std::string operand_node_id_str; // 这个变量将存储数据依赖边的源节点ID

                if (llvm::Instruction* operand_inst = llvm::dyn_cast<llvm::Instruction>(operand_val)) {
                    // 操作数是另一个指令的结果
                    operand_node_id_str = "inst_" + std::to_string(reinterpret_cast<uintptr_t>(operand_inst));
                } else if (llvm::BasicBlock* operand_bb = llvm::dyn_cast<llvm::BasicBlock>(operand_val)) {
                    // *** 修改点：操作数是一个基本块 (label) ***
                    // 直接使用这个基本块已经创建的 bb_... 节点的 ID 作为数据依赖的源
                    // 我们在函数开始时已经预先创建了所有 bb_... 节点
                    llvm::raw_string_ostream bb_ref_id_stream(operand_node_id_str);
                    bb_ref_id_stream << "bb_" << reinterpret_cast<uintptr_t>(operand_bb);
                    // operand_node_id_str 现在是 "bb_..."
                } else {
                    // 操作数是其他类型的 Value (常量、参数、全局变量等)
                    // 沿用之前的逻辑，创建或引用 val_... 节点
                    operand_node_id_str = "val_" + std::to_string(reinterpret_cast<uintptr_t>(operand_val));

                    if (g.node_map.find(operand_node_id_str) == g.node_map.end()) {
                        IRNode val_node_obj(operand_node_id_str);

                        if (llvm::ConstantInt* ci = llvm::dyn_cast<llvm::ConstantInt>(operand_val)) {
                            val_node_obj.type = "ConstantInt";
                            val_node_obj.attributes[NodeAttributes::LlvmType] = "i" + std::to_string(ci->getBitWidth());
                            val_node_obj.attributes[NodeAttributes::Value] = std::to_string(ci->getSExtValue());
                        } else if (llvm::ConstantFP* cfp = llvm::dyn_cast<llvm::ConstantFP>(operand_val)) {
                            val_node_obj.type = "ConstantFP";
                            if (cfp->getType()->isFloatTy()) val_node_obj.attributes[NodeAttributes::LlvmType] = "float";
                            else if (cfp->getType()->isDoubleTy()) val_node_obj.attributes[NodeAttributes::LlvmType] = "double";
                            val_node_obj.attributes[NodeAttributes::Value] = std::to_string(cfp->getValueAPF().convertToDouble());
                        } else if (llvm::Argument* arg = llvm::dyn_cast<llvm::Argument>(operand_val)) {
                            val_node_obj.type = "FunctionArgument";
                            std::string arg_type_str;
                            llvm::raw_string_ostream rso_arg_type(arg_type_str);
                            arg->getType()->print(rso_arg_type);
                            val_node_obj.attributes[NodeAttributes::LlvmType] = rso_arg_type.str();
                            if(arg->hasName()) val_node_obj.attributes[NodeAttributes::Name] = arg->getName().str();
                            val_node_obj.attributes[NodeAttributes::ArgNo] = std::to_string(arg->getArgNo());
                        } else if (llvm::GlobalVariable* gv = llvm::dyn_cast<llvm::GlobalVariable>(operand_val)) {
                            val_node_obj.type = "GlobalVariable";
                            if(gv->hasName()) val_node_obj.attributes[NodeAttributes::Name] = gv->getName().str();
                            std::string gv_type_str;
                            llvm::raw_string_ostream rso_gv_type(gv_type_str);
                            gv->getValueType()->print(rso_gv_type);
                            val_node_obj.attributes[NodeAttributes::LlvmType] = rso_gv_type.str();
                        } else if (llvm::Function* func_ref = llvm::dyn_cast<llvm::Function>(operand_val)) {
                            val_node_obj.type = "FunctionReference";
                            if(func_ref->hasName()) val_node_obj.attributes[NodeAttributes::Name] = func_ref->getName().str();
                            std::string func_type_str;
                            llvm::raw_string_ostream rso_func_type(func_type_str);
                            func_ref->getFunctionType()->print(rso_func_type);
                            val_node_obj.attributes[NodeAttributes::LlvmType] = rso_func_type.str();
                        } else if (llvm::isa<llvm::ConstantPointerNull>(operand_val)) {
                            val_node_obj.type = "ConstantPointerNull";
                            // ... (获取类型)
                        } else if (llvm::isa<llvm::UndefValue>(operand_val)) {
                            val_node_obj.type = "UndefValue";
                            // ... (获取类型)
                        } else {
                            val_node_obj.type = "GenericValue";
                            std::string generic_type_str;
                            llvm::raw_string_ostream rso_gen_type(generic_type_str);
                            operand_val->getType()->print(rso_gen_type);
                            val_node_obj.attributes[NodeAttributes::LlvmType] = generic_type_str;
                            if (generic_type_str == "label") { // 双重检查，理论上不应该到这里
                                std::cerr << "[Warning] GenericValue encountered with llvm_type 'label' for operand of inst "
                                          << inst_id_str << " in function " << func.name << ". This might indicate an unhandled BasicBlock case." << std::endl;
                            }
                        }

                        if (!val_node_obj.type.empty()) {
                            g.add_node_object(val_node_obj);
                        }
                    }
                }

                // 添加数据依赖边
                // 确保源节点 ID (operand_node_id_str) 非空且确实存在于图中
                if (!operand_node_id_str.empty() && g.node_map.count(operand_node_id_str)) {
                    g.add_edge(operand_node_id_str, inst_id_str, "data_dep");
                } else if (!operand_node_id_str.empty()) {
                    // 如果 operand_node_id_str 不为空但节点不存在，这通常不应该发生，
                    // 因为指令操作数要么是已创建的指令节点，要么是已创建的BB节点，要么是新创建的val节点。
                    std::cerr << "[Error] Data dependency source node " << operand_node_id_str
                              << " not found in graph for instruction " << inst_id_str
                              << " in function " << func.name << std::endl;
                }
            }
        } // 结束指令遍历

        // 添加控制流边 (bb -> succ_bb)
        std::string current_bb_id = "bb_" + std::to_string(reinterpret_cast<uintptr_t>(bb));
        for (auto* succ_bb : llvm::successors(bb)) {
            if (!succ_bb) continue;
            std::string succ_bb_id;
            llvm::raw_string_ostream succ_bb_id_stream(succ_bb_id);
            succ_bb_id_stream << "bb_" << reinterpret_cast<uintptr_t>(succ_bb);
            succ_bb_id_stream.flush();

            // 确保后继基本块节点也已存在 (应该在最开始的循环中已添加)
            if (g.node_map.count(succ_bb_id)) {
                g.add_edge(current_bb_id, succ_bb_id, "control_flow");
            } else {
                std::cerr << "[Error] Successor BasicBlock node " << succ_bb_id << " not found in graph for function " << func.name << std::endl;
            }
        }
    } // 结束基本块遍历
    return g;
}
/**
 * @brief 遍历所有的IRFunction,构造每个函数的图
 * @param funcs IRFunction列表
 * @return  <id,IRGraph>映射集合map
 */
std::unordered_map<std::string, IRGraph> build_all_cpgs(const std::vector<IRFunction>& funcs) {
    std::unordered_map<std::string, IRGraph> graph_map;
    for (const auto& f : funcs) {
        graph_map[f.name] = build_full_cpg(f);
    }
    return graph_map;
}


std::unordered_map<std::string, IRFileGraph> build_all_file_cpgs(const std::vector<IRModuleUnit>& modules) {
    std::unordered_map<std::string, IRFileGraph> file_graphs;

    for (const auto& mod : modules) {
        IRFileGraph file_graph(mod.file_path,mod.problem_id);

        for (const auto& func : mod.functions) {
            IRGraph g = build_full_cpg(func);
            
            file_graph.add_function_graph(g);
            add_call_edges_to_graph(func, file_graph);
        }

        file_graphs[mod.file_path] = std::move(file_graph);
    }

    return file_graphs;
}
