#!/usr/bin/env python3
"""
完整的PyRosetta ΔΔG单体预测工具
作者: 基于PyRosetta的稳健实现
"""

import pyrosetta
from pyrosetta import pose_from_pdb, create_score_function
from pyrosetta.rosetta.protocols.simple_moves import MutateResidue
from pyrosetta.rosetta.core.scoring import get_score_function
from pyrosetta.rosetta.protocols.minimization_packing import MinMover, PackRotamersMover
from pyrosetta.rosetta.core.kinematics import MoveMap
from pyrosetta.rosetta.core.pack.task import TaskFactory
from pyrosetta.rosetta.core.pack.task.operation import OperateOnResidueSubset, RestrictToRepacking, RestrictAbsentCanonicalAAS
from pyrosetta.rosetta.core.select.residue_selector import ResidueIndexSelector
from pyrosetta.rosetta.core.chemical import ChemicalManager

import pandas as pd
import os
import sys
from typing import List, Dict, Optional, Union

class CompleteDDGPredictor:
    """
    完整的ΔΔG单体预测类
    支持单点突变、能量最小化和构象优化
    """
    
    def __init__(self, score_function: str = "ref2015", mute_output: bool = True):
        """
        初始化预测器
        
        Args:
            score_function: 评分函数名称
            mute_output: 是否静默输出
        """
        # PyRosetta初始化选项
        init_options = ""
        if mute_output:
            init_options += "-mute all"
        
        try:
            pyrosetta.init(init_options)
            print("✓ PyRosetta初始化成功")
        except Exception as e:
            print(f"✗ PyRosetta初始化失败: {e}")
            sys.exit(1)
        
        # 创建评分函数
        try:
            self.scorefxn = create_score_function(score_function)
            print(f"✓ 评分函数 '{score_function}' 加载成功")
        except:
            try:
                self.scorefxn = get_score_function()
                print("✓ 使用默认评分函数")
            except Exception as e:
                print(f"✗ 评分函数加载失败: {e}")
                sys.exit(1)
        
        # 初始化工具
        self.mutator = MutateResidue()
        
        # 氨基酸代码映射
        self.aa_one_to_three = {
            'A': 'ALA', 'C': 'CYS', 'D': 'ASP', 'E': 'GLU', 'F': 'PHE',
            'G': 'GLY', 'H': 'HIS', 'I': 'ILE', 'K': 'LYS', 'L': 'LEU',
            'M': 'MET', 'N': 'ASN', 'P': 'PRO', 'Q': 'GLN', 'R': 'ARG',
            'S': 'SER', 'T': 'THR', 'V': 'VAL', 'W': 'TRP', 'Y': 'TYR'
        }
        
        self.aa_three_to_one = {v: k for k, v in self.aa_one_to_three.items()}
        
        print("✓ DDG预测器初始化完成")
    
    def load_structure(self, pdb_file: str) -> pyrosetta.Pose:
        """
        加载蛋白结构
        
        Args:
            pdb_file: PDB文件路径
            
        Returns:
            pyrosetta.Pose对象
        """
        if not os.path.exists(pdb_file):
            raise FileNotFoundError(f"PDB文件不存在: {pdb_file}")
        
        try:
            pose = pose_from_pdb(pdb_file)
            print(f"✓ 结构加载成功: {pdb_file}")
            print(f"  - 残基数: {pose.total_residue()}")
            print(f"  - 序列: {pose.sequence()}")
            
            # 显示结构信息
            if pose.pdb_info():
                first_res = pose.pdb_info().number(1)
                last_res = pose.pdb_info().number(pose.total_residue())
                print(f"  - PDB编号范围: {first_res}-{last_res}")
            
            return pose
            
        except Exception as e:
            raise Exception(f"结构加载失败: {e}")
    
    def validate_residue_access(self, pose: pyrosetta.Pose, residue_num: int) -> bool:
        """
        验证残基访问是否安全
        
        Args:
            pose: 蛋白结构
            residue_num: 残基序号
            
        Returns:
            bool: 是否安全
        """
        if residue_num < 1 or residue_num > pose.total_residue():
            raise ValueError(f"残基序号 {residue_num} 超出范围 (1-{pose.total_residue()})")
        
        try:
            residue = pose.residue(residue_num)
            print(f"  - 残基 {residue_num}: {residue.name3()} ({residue.name1()})")
            return True
        except Exception as e:
            raise ValueError(f"无法访问残基 {residue_num}: {e}")
    
    def convert_aa_code(self, aa_code: str) -> str:
        """
        转换氨基酸代码
        
        Args:
            aa_code: 氨基酸代码（单字母或三字母）
            
        Returns:
            str: 三字母代码
        """
        aa_code = aa_code.upper().strip()
        
        if len(aa_code) == 1 and aa_code in self.aa_one_to_three:
            return self.aa_one_to_three[aa_code]
        elif len(aa_code) == 3 and aa_code in self.aa_three_to_one:
            return aa_code
        else:
            raise ValueError(f"无法识别的氨基酸代码: '{aa_code}'")
    
    def parse_mutation_string(self, mutation_string: str, pose: pyrosetta.Pose = None) -> Dict:
        """
        解析突变字符串
        
        Args:
            mutation_string: 突变字符串
            pose: 蛋白结构（用于验证）
            
        Returns:
            Dict: 解析后的突变信息
        """
        mutation_string = mutation_string.strip().upper()
        
        result = {
            'original_string': mutation_string,
            'residue_num': None,
            'wild_type': None,
            'mutant': None,
            'pdb_number': None
        }
        
        try:
            if '>' in mutation_string:
                # 格式: "50A>V" 或 "A50>V"
                parts = mutation_string.split('>')
                if len(parts) != 2:
                    raise ValueError("无效的突变格式")
                
                left_part = parts[0]
                result['mutant'] = parts[1]
                
                # 提取残基序号和野生型
                if left_part[0].isalpha():
                    # 格式: "A50>V"
                    result['wild_type'] = left_part[0]
                    result['residue_num'] = int(''.join(filter(str.isdigit, left_part[1:])))
                else:
                    # 格式: "50A>V"
                    result['residue_num'] = int(''.join(filter(str.isdigit, left_part)))
                    result['wild_type'] = left_part[-1]
                    
            elif mutation_string[0].isalpha() and mutation_string[-1].isalpha():
                # 格式: "A50V"
                result['wild_type'] = mutation_string[0]
                result['mutant'] = mutation_string[-1]
                result['residue_num'] = int(''.join(filter(str.isdigit, mutation_string[1:-1])))
                
            else:
                # 格式: "50V" - 从结构中获取野生型
                result['residue_num'] = int(''.join(filter(str.isdigit, mutation_string[:-1])))
                result['mutant'] = mutation_string[-1]
                
                if pose is not None:
                    result['wild_type'] = pose.residue(result['residue_num']).name1()
                else:
                    raise ValueError("需要蛋白结构来解析简化格式突变")
            
            # 验证氨基酸代码
            result['wild_type_3'] = self.convert_aa_code(result['wild_type'])
            result['mutant_3'] = self.convert_aa_code(result['mutant'])
            
            # 如果是PDB编号，转换为pose编号
            if pose is not None and pose.pdb_info():
                result['pdb_number'] = result['residue_num']
                # 这里可以添加PDB到pose编号的转换逻辑
            
            return result
            
        except Exception as e:
            raise ValueError(f"解析突变字符串 '{mutation_string}' 失败: {e}")
    
    def minimize_structure(self, pose: pyrosetta.Pose, max_iter: int = 1000) -> pyrosetta.Pose:
        """
        能量最小化结构
        
        Args:
            pose: 蛋白结构
            max_iter: 最大迭代次数
            
        Returns:
            最小化后的结构
        """
        print("  - 执行能量最小化...")
        
        # 创建移动映射
        movemap = MoveMap()
        movemap.set_bb(True)   # 允许骨架移动
        movemap.set_chi(True)  # 允许侧链移动
        movemap.set_jump(True) # 允许跳跃移动
        
        # 创建最小化移动器
        min_mover = MinMover()
        min_mover.movemap(movemap)
        min_mover.score_function(self.scorefxn)
        min_mover.tolerance(0.01)
        min_mover.max_iter(max_iter)
        
        # 执行最小化
        min_mover.apply(pose)
        
        return pose
    
    def mutate_residue_safe(self, pose: pyrosetta.Pose, residue_num: int, mutant_aa: str) -> bool:
        """
        安全执行残基突变
        
        Args:
            pose: 蛋白结构
            residue_num: 残基序号
            mutant_aa: 突变后氨基酸（单字母）
            
        Returns:
            bool: 是否成功
        """
        try:
            # 验证残基访问
            self.validate_residue_access(pose, residue_num)
            
            # 获取当前残基信息
            current_residue = pose.residue(residue_num)
            current_aa = current_residue.name1()
            current_aa_3 = current_residue.name3()
            
            # 转换突变氨基酸代码
            mutant_aa_3 = self.convert_aa_code(mutant_aa)
            
            print(f"  - 执行突变: {current_aa_3}{residue_num}{mutant_aa_3} ({current_aa}{residue_num}{mutant_aa})")
            
            # 设置突变
            self.mutator.set_target(residue_num)
            self.mutator.set_res_name(mutant_aa_3)
            
            # 执行突变
            self.mutator.apply(pose)
            
            # 验证突变结果
            new_residue = pose.residue(residue_num)
            if new_residue.name3() != mutant_aa_3:
                raise ValueError(f"突变失败: 期望 {mutant_aa_3}, 实际 {new_residue.name3()}")
            
            print(f"  - 突变成功: {new_residue.name3()} ({new_residue.name1()})")
            return True
            
        except Exception as e:
            print(f"  - 突变失败: {e}")
            return False
    
    def calculate_ddg(self, pdb_file: str, mutation_string: str, 
                     minimize: bool = True, relax: bool = False) -> Dict:
        """
        计算单点突变的ΔΔG
        
        Args:
            pdb_file: PDB文件路径
            mutation_string: 突变字符串
            minimize: 是否进行能量最小化
            relax: 是否进行结构松弛
            
        Returns:
            Dict: 计算结果
        """
        result = {
            'mutation': mutation_string,
            'ddg': None,
            'wt_score': None,
            'mut_score': None,
            'status': 'failed',
            'error': None,
            'position': None,
            'wild_type': None,
            'mutant': None
        }
        
        try:
            print(f"\n▶ 处理突变: {mutation_string}")
            
            # 步骤1: 加载结构
            pose = self.load_structure(pdb_file)
            
            # 步骤2: 解析突变字符串
            mutation_info = self.parse_mutation_string(mutation_string, pose)
            result['position'] = mutation_info['residue_num']
            result['wild_type'] = mutation_info['wild_type']
            result['mutant'] = mutation_info['mutant']
            
            # 步骤3: 验证野生型
            current_aa = pose.residue(mutation_info['residue_num']).name1()
            if current_aa != mutation_info['wild_type']:
                print(f"  ⚠ 警告: 位置 {mutation_info['residue_num']} 期望 {mutation_info['wild_type']} 但实际是 {current_aa}")
            
            # 步骤4: 保存野生型结构
            wt_pose = pose.clone()
            
            # 步骤5: 计算野生型能量
            if minimize:
                wt_pose = self.minimize_structure(wt_pose)
            
            wt_score = self.scorefxn(wt_pose)
            result['wt_score'] = wt_score
            print(f"  - 野生型能量: {wt_score:.2f}")
            
            # 步骤6: 执行突变
            mut_pose = wt_pose.clone()
            if not self.mutate_residue_safe(mut_pose, mutation_info['residue_num'], mutation_info['mutant']):
                raise ValueError("突变执行失败")
            
            # 步骤7: 计算突变体能量
            if minimize:
                mut_pose = self.minimize_structure(mut_pose)
            
            mut_score = self.scorefxn(mut_pose)
            result['mut_score'] = mut_score
            print(f"  - 突变体能量: {mut_score:.2f}")
            
            # 步骤8: 计算ΔΔG
            ddg = mut_score - wt_score
            result['ddg'] = ddg
            result['status'] = 'success'
            
            stability = "稳定" if ddg < 0 else "不稳定"
            print(f"  - ΔΔG = {ddg:.2f} kcal/mol ({stability})")
            
            return result
            
        except Exception as e:
            error_msg = str(e)
            result['error'] = error_msg
            print(f"  ✗ 错误: {error_msg}")
            return result
    
    def batch_predict_ddg(self, pdb_file: str, mutation_list: List[str], 
                         minimize: bool = True, output_file: str = None) -> pd.DataFrame:
        """
        批量预测多个突变的ΔΔG
        
        Args:
            pdb_file: PDB文件路径
            mutation_list: 突变列表
            minimize: 是否最小化
            output_file: 输出文件路径
            
        Returns:
            pd.DataFrame: 结果数据框
        """
        print("=" * 60)
        print("开始批量ΔΔG预测")
        print("=" * 60)
        
        results = []
        
        for i, mutation in enumerate(mutation_list, 1):
            print(f"\n[{i}/{len(mutation_list)}]")
            
            result = self.calculate_ddg(pdb_file, mutation, minimize)
            results.append(result)
        
        # 转换为DataFrame
        df = pd.DataFrame(results)
        
        # 分析结果
        successful = df[df['status'] == 'success']
        failed = df[df['status'] == 'failed']
        
        print("\n" + "=" * 60)
        print("预测完成摘要")
        print("=" * 60)
        print(f"总突变数: {len(mutation_list)}")
        print(f"成功计算: {len(successful)}")
        print(f"失败计算: {len(failed)}")
        
        if len(successful) > 0:
            avg_ddg = successful['ddg'].mean()
            stabilizing = len(successful[successful['ddg'] < 0])
            destabilizing = len(successful[successful['ddg'] > 0])
            neutral = len(successful[successful['ddg'].abs() < 0.5])
            
            print(f"平均ΔΔG: {avg_ddg:.2f} kcal/mol")
            print(f"稳定突变: {stabilizing}")
            print(f"不稳定突变: {destabilizing}")
            print(f"中性突变: {neutral}")
            
            # 显示前5个最稳定和最不稳定的突变
            if len(successful) >= 5:
                print("\n最稳定的5个突变:")
                stable_top5 = successful.nsmallest(5, 'ddg')[['mutation', 'ddg']]
                for _, row in stable_top5.iterrows():
                    print(f"  {row['mutation']}: {row['ddg']:.2f} kcal/mol")
                
                print("\n最不稳定的5个突变:")
                unstable_top5 = successful.nlargest(5, 'ddg')[['mutation', 'ddg']]
                for _, row in unstable_top5.iterrows():
                    print(f"  {row['mutation']}: {row['ddg']:.2f} kcal/mol")
        
        # 保存结果
        if output_file:
            df.to_csv(output_file, index=False)
            print(f"\n结果已保存至: {output_file}")
        
        return df
    
    def find_minimum_energy_conformation(self, pose: pyrosetta.Pose, cycles: int = 3) -> pyrosetta.Pose:
        """
        寻找最低能量构象
        
        Args:
            pose: 蛋白结构
            cycles: 优化循环次数
            
        Returns:
            最低能量构象
        """
        print("寻找最低能量构象...")
        
        best_pose = pose.clone()
        best_score = self.scorefxn(pose)
        
        for cycle in range(cycles):
            print(f"  循环 {cycle + 1}/{cycles}")
            
            test_pose = best_pose.clone()
            
            # 侧链重打包
            tf = TaskFactory()
            tf.push_back(RestrictToRepacking())
            packer = PackRotamersMover(self.scorefxn)
            packer.task_factory(tf)
            packer.apply(test_pose)
            
            # 能量最小化
            test_pose = self.minimize_structure(test_pose)
            
            current_score = self.scorefxn(test_pose)
            
            if current_score < best_score:
                best_score = current_score
                best_pose = test_pose.clone()
                print(f"  ✓ 发现更好构象: {best_score:.2f}")
        
        print(f"最低能量: {best_score:.2f} kcal/mol")
        return best_pose


def main():
    """主函数 - 使用示例"""
    
    # 初始化预测器
    predictor = CompleteDDGPredictor(mute_output=True)
    
    # 示例突变列表
    mutations = [
        "P3N",    # 丙氨酸50突变为缬氨酸
        "S6Y",    # 亮氨酸25突变为丙氨酸  
        "S7L",    # 亮氨酸25突变为丙氨酸  
        "S9C",    # 亮氨酸25突变为丙氨酸  
        "S9Y",    # 亮氨酸25突变为丙氨酸  
        "S9C",    # 亮氨酸25突变为丙氨酸  
        "S9N",    # 亮氨酸25突变为丙氨酸  
        "S9I",    # 亮氨酸25突变为丙氨酸  
        "N11S",    # 亮氨酸25突变为丙氨酸  
        "F14M",    # 亮氨酸25突变为丙氨酸  
    ]
    
    # 批量预测
    path = './AZD_wt_cut/'
    results_df = predictor.batch_predict_ddg(
        pdb_file = path + "AZD8895_mt_97to116_clean.pdb",  # 替换为您的PDB文件
        mutation_list=mutations,
        minimize=True,
        output_file= path +"AZD8895_mt_97to116_clean_ddg_results.csv"
    )
    
    return results_df


if __name__ == "__main__":
    # 运行示例
    results = main()
    
    # 如果需要交互式使用，可以取消下面的注释
    """
    AZD8895_mt_to121_revH_clean
    # 交互式使用示例
    predictor = CompleteDDGPredictor()
    
    # 单个突变预测
    result = predictor.calculate_ddg(
        pdb_file="AZD8895_25_clean.pdb",
        mutation_string="C101A",
        minimize=True
    )
    
    print(f"结果: {result}")
    """

