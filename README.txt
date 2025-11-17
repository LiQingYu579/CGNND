===+++欢迎复现本实验+++===


###datasets###
---该目录存放的是数据集，其结构如下：
——OJCLONE
        |—OJClone_c
        |—OJClone_ll
        |—OJClone_ll_CSV

###dll###
---该目录存放的是动态库dll


###CGNND###
---分为两个模块：
——CPG构造模块
——深度学习模块

====CPG构造模块====
****编译需要的环境依赖：
	1> LLVM 20.1.3
	2> CMake 3.31.3
	3> Ninja 1.12.1
	4> g++ 14.2.0
	5> graphviz 12.1.2

****编译步骤：
	1> cd ./build/
	2> cmake -G "Ninja"  ..
	3> ninja

****运行环境：
	1> linux直接运行
	1> windows需要链接库（也可以将dll目录的库文件复制到build/）

****运行步骤：
	> 先将OJClone_c数据集批处理成LLVM IR（需要LLVM环境，若无可跳下一步）
	> 输入为LLVM IR（需要将OJClone_ll复制在CGNND/）
	> 命令格式(假设在build/)：$ ./llvm_cpg.exe -i ../OJClone_ll/ -o ../out/
	> 如果不加 --no-dot 会比较慢
	> 运行成功后，会在CGNND/data/下看见输出的csv格式CPG，在CGNND/out/下看见输出的png格式CPG

====深度学习模块====
****前言：
	> 该模块与CPG生成模块无耦合，即，可独立运行。
	> 如果在上一步生成CPG不成功的话，可以直接将OJClone_ll_CSV数据集手动导入至CGNND/data/(例如data/1/、data/2/)
****运行环境：
	> PyTorch Geometric version: 2.6.1
	> PyTorch version: 2.7.0+cu126
	> 可能还需要有pd等库，结合报错手动使用pip安装。

****运行步骤：
	> 参数：在main.py中设置
	> 运行命令（假设在python/）：$ python -m main



!若有疑问，请联系作者
***作者：sasara
***Email ：ongaurlau@163.com