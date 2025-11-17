#!/bin/bash
set -e

# ======================================
# LLVM-CPG Builder 脚本 (放在 scripts/)
# ======================================

# 颜色定义
YELLOW='\033[1;33m'
GREEN='\033[1;32m'
NC='\033[0m' # 无色

# 脚本自身所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 项目根目录
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# 默认输入输出路径
INPUT_DIR="$PROJECT_ROOT/test"
OUTPUT_DIR="$PROJECT_ROOT/out"
BUILD_DIR="$PROJECT_ROOT/build"

# 参数准备
EXTRA_ARGS=()

# 解析自定义参数
while [[ $# -gt 0 ]]; do
    case "$1" in
        -i)
            INPUT_DIR="$2"
            shift 2
            ;;
        -o)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --statistics-only|--no-dot|--no-csv)
            EXTRA_ARGS+=("$1")
            shift
            ;;
        -h|--help)
            echo "Usage: bash scripts/run_cpg.sh [options]"
            echo ""
            echo "Options:"
            echo "  -i <input_dir>        Specify input LLVM IR directory (default: ./test)"
            echo "  -o <output_dir>       Specify output directory (default: ./out)"
            echo "  --statistics-only     Only print CPG statistics"
            echo "  --no-dot              Do not output DOT files"
            echo "  --no-csv              Do not output CSV files"
            echo "  -h, --help            Show this help message"
            exit 0
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

# 创建输出目录
mkdir -p "$OUTPUT_DIR"


# 切到 build 目录执行
cd "$BUILD_DIR" || { echo -e "${YELLOW}[Warning] Build directory not found!${NC}"; exit 1; }


# 显示配置信息
echo -e "${GREEN}[INFO] Running LLVM-CPG Builder${NC}"
echo -e "${GREEN}Input Directory :${NC} $INPUT_DIR"
echo -e "${GREEN}Output Directory:${NC} $OUTPUT_DIR"
echo -e "${GREEN}Extra Options   :${NC} ${EXTRA_ARGS[*]}"

# 执行主程序
./llvm-cpg.exe -i "$INPUT_DIR" -o "$OUTPUT_DIR" "${EXTRA_ARGS[@]}"

# 打印完成提示
echo -e "${GREEN}[INFO] Done. Output saved to: $OUTPUT_DIR${NC}"

# 暂停（兼容 Windows Git Bash）
read -n 1 -s -r -p "Press any key to exit..."
echo
