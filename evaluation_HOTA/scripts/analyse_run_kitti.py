
""" run_kitti.py

Run example:
run_kitti.py --USE_PARALLEL False --METRICS Hota --TRACKERS_TO_EVAL CIWT

Command Line Arguments: Defaults, # Comments
    Eval arguments:
        'USE_PARALLEL': False,
        'NUM_PARALLEL_CORES': 8,
        'BREAK_ON_ERROR': True,
        'PRINT_RESULTS': True,
        'PRINT_ONLY_COMBINED': False,
        'PRINT_CONFIG': True,
        'TIME_PROGRESS': True,
        'OUTPUT_SUMMARY': True,
        'OUTPUT_DETAILED': True,
        'PLOT_CURVES': True,
    Dataset arguments:
        'GT_FOLDER': os.path.join(code_path, 'data/gt/kitti/kitti_2d_box_train'),  # Location of GT data
        'TRACKERS_FOLDER': os.path.join(code_path, 'data/trackers/kitti/kitti_2d_box_train/'),  # Trackers location
        'OUTPUT_FOLDER': None,  # Where to save eval results (if None, same as TRACKERS_FOLDER)
        'TRACKERS_TO_EVAL': None,  # Filenames of trackers to eval (if None, all in folder)
        'CLASSES_TO_EVAL': ['car', 'pedestrian'],  # Valid: ['car', 'pedestrian']
        'SPLIT_TO_EVAL': 'training',  # Valid: 'training', 'val', 'training_minus_val', 'test'
        'INPUT_AS_ZIP': False,  # Whether tracker input files are zipped
        'PRINT_CONFIG': True,  # Whether to print current config
        'TRACKER_SUB_FOLDER': 'data',  # Tracker files are in TRACKER_FOLDER/tracker_name/TRACKER_SUB_FOLDER
        'OUTPUT_SUB_FOLDER': ''  # Output files are saved in OUTPUT_FOLDER/tracker_name/OUTPUT_SUB_FOLDER
    Metric arguments:
        'METRICS': ['Hota','Clear', 'ID', 'Count']
"""

import sys
import os
import argparse
import numpy as np
from multiprocessing import freeze_support

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import trackeval  # noqa: E402
from trackeval.metrics.analyse_hota import HOTA as AnalyseHOTA  # noqa: E402
from trackeval.datasets.analyse_kitti_2d_box import AnalyseKitti2DBox  # noqa: E402

def _print_analysis_results(results, dataset_list, metrics_list, metrics_config, sequences_with_matrices=None):
    """打印每个序列的分析结果
    sequences_with_matrices: 需要显示匹配矩阵的序列列表（格式：["0001", "0002", ...]），如果为None或空列表，则不显示匹配矩阵
    """
    if 'HOTA' not in metrics_config['METRICS']:
        return
    
    # 如果没有指定序列列表，则不显示匹配矩阵
    if sequences_with_matrices is None:
        sequences_with_matrices = []
    
    print("\n" + "="*80)
    print("HOTA指标分析 - 影响HOTA最大的3个轨迹ID")
    print("="*80)
    
    # results的结构: output_res[dataset_name][tracker] = res
    # res的结构: res[seq][class][metric_name]
    output_res, output_msg = results
    
    for dataset in dataset_list:
        dataset_name = dataset.get_name()
        if dataset_name not in output_res:
            continue
        
        for tracker in dataset.tracker_list:
            if tracker not in output_res[dataset_name]:
                continue
            
            res = output_res[dataset_name][tracker]
            if res is None:
                continue
            
            for cls in dataset.class_list:
                # 遍历每个序列
                for seq_key in sorted(res.keys()):
                    if seq_key == 'COMBINED_SEQ':
                        continue
                    
                    if cls not in res[seq_key]:
                        continue
                    
                    seq_result = res[seq_key][cls]
                    if 'HOTA' not in seq_result:
                        continue
                    
                    hota_result = seq_result['HOTA']
                    if 'track_analysis' not in hota_result:
                        continue
                    
                    analysis = hota_result['track_analysis']
                    top_3 = analysis.get('top_3_worst_tracks', [])
                    
                    if len(top_3) == 0:
                        continue
                    
                    print(f"\n序列 {seq_key} - {cls}:")
                    print("-" * 80)
                    
                    for idx, track_info in enumerate(top_3, 1):
                        # 显示原始GT ID和原始帧数
                        original_gt_id = track_info.get('original_gt_id', track_info['gt_id'])
                        original_frame_count = track_info.get('original_frame_count', track_info['gt_det_count'])
                        print(f"\n第{idx}个影响最大的轨迹ID: 原始GT_ID {original_gt_id} (内部ID: {track_info['gt_id']})")
                        print(f"  原始GT文件中的帧数: {original_frame_count}")
                        print(f"  过滤后的GT检测数: {track_info['gt_det_count']}")
                        print(f"  成功匹配数: {track_info['total_matched']}")
                        print(f"  匹配率: {track_info['match_rate']:.2%}")
                        print(f"  平均相似度: {track_info['avg_similarity']:.4f}")
                        print(f"  ID切换次数: {track_info['id_switches']}")
                        print(f"  关联准确度(AssA): {track_info['ass_a_score']:.4f}")
                        print(f"  检测准确度(DetA): {track_info['det_a']:.4f}")
                        print(f"  HOTA贡献: {track_info['hota_contribution']:.4f}")
                        
                        if len(track_info['matched_tracker_ids']) > 0:
                            print(f"  匹配到的Tracker ID: {track_info['matched_tracker_ids']}")
                        else:
                            print(f"  匹配到的Tracker ID: 无")
                        
                        if len(track_info['issues']) > 0:
                            print(f"  问题分析:")
                            for issue in track_info['issues']:
                                print(f"    - {issue}")
                        else:
                            print(f"  问题分析: 无明显问题")
                        
                        # 打印每一帧的匈牙利匹配矩阵（仅在序列在列表中时）
                        should_show_matrices = (sequences_with_matrices is not None and 
                                                len(sequences_with_matrices) > 0 and 
                                                seq_key in sequences_with_matrices)
                        
                        if should_show_matrices and 'frame_matrices' in track_info and len(track_info['frame_matrices']) > 0:
                            original_gt_id = track_info.get('original_gt_id', track_info['gt_id'])
                            print(f"\n  每一帧的匈牙利匹配矩阵 (原始GT_ID {original_gt_id}, 内部ID {track_info['gt_id']}):")
                            print(f"  说明: 矩阵值 = global_alignment_score × IoU，值越大表示匹配越好")
                            for frame_info in track_info['frame_matrices']:
                                frame_num = frame_info['frame']
                                gt_ids = frame_info['gt_ids']
                                tracker_ids = frame_info['tracker_ids']
                                score_matrix = np.array(frame_info['score_matrix'])
                                
                                print(f"\n    帧 {frame_num}:")
                                print(f"      GT IDs (行): {gt_ids}")
                                print(f"      Tracker IDs (列): {tracker_ids}")
                                print(f"      匹配分数矩阵:")
                                
                                # 打印矩阵表头
                                print("      " + " " * 8, end="")
                                for tid in tracker_ids:
                                    print(f"TID{tid:>6}", end="")
                                print()
                                
                                # 打印矩阵内容
                                original_gt_id = track_info.get('original_gt_id', track_info['gt_id'])
                                for i, gid in enumerate(gt_ids):
                                    # 注意：这里的gid是重新映射后的ID，需要找到对应的原始ID
                                    # 但由于我们只标记当前分析的轨迹，所以只需要标记匹配的ID
                                    marker = " <--" if gid == track_info['gt_id'] else "    "
                                    print(f"      GID{gid:3d}{marker}", end="")
                                    for j in range(len(tracker_ids)):
                                        score = score_matrix[i, j]
                                        print(f"{score:8.4f}", end="")
                                    print()
                    
                    print("-" * 80)

def eval_kitti(analysis_sequences_with_matrices=None):
    """
    运行KITTI评估
    analysis_sequences_with_matrices: 需要显示匹配矩阵的序列号列表（如[1, 2, 20]），如果为None或空列表，则不显示匹配矩阵
    """
    freeze_support()

    # Command line interface:
    default_eval_config = trackeval.Evaluator.get_default_eval_config()
    default_eval_config['DISPLAY_LESS_PROGRESS'] = False
    default_dataset_config = AnalyseKitti2DBox.get_default_dataset_config()
    default_metrics_config = {'METRICS': ['HOTA', 'CLEAR', 'Identity']}
    config = {**default_eval_config, **default_dataset_config, **default_metrics_config}  # Merge default configs
    parser = argparse.ArgumentParser()
    for setting in config.keys():
        if type(config[setting]) == list or type(config[setting]) == type(None):
            parser.add_argument("--" + setting, nargs='+')
        else:
            parser.add_argument("--" + setting)
    args = parser.parse_args().__dict__
    for setting in args.keys():
        if args[setting] is not None:
            if type(config[setting]) == type(True):
                if args[setting] == 'True':
                    x = True
                elif args[setting] == 'False':
                    x = False
                else:
                    raise Exception('Command line parameter ' + setting + 'must be True or False')
            elif type(config[setting]) == type(1):
                x = int(args[setting])
            elif type(args[setting]) == type(None):
                x = None
            else:
                x = args[setting]
            config[setting] = x
    eval_config = {k: v for k, v in config.items() if k in default_eval_config.keys()}
    dataset_config = {k: v for k, v in config.items() if k in default_dataset_config.keys()}
    metrics_config = {k: v for k, v in config.items() if k in default_metrics_config.keys()}

    # Run code
    evaluator = trackeval.Evaluator(eval_config)
    dataset_list = [AnalyseKitti2DBox(dataset_config)]
    metrics_list = []
    
    # Get sequences_with_matrices from parameter or config
    sequences_with_matrices = analysis_sequences_with_matrices
    if sequences_with_matrices is None:
        sequences_with_matrices = config.get('analysis_sequences_with_matrices', None)
    
    # Convert to list of strings with zero-padding (e.g., [1, 2, 20] -> ["0001", "0002", "0020"])
    if sequences_with_matrices is not None:
        sequences_with_matrices = [str(seq).zfill(4) for seq in sequences_with_matrices]
    
    # Create metric config for AnalyseHOTA
    metric_config = type('Config', (), {})()
    metric_config.sequences_with_matrices = sequences_with_matrices
    
    for metric in [AnalyseHOTA, trackeval.metrics.CLEAR, trackeval.metrics.Identity]:
        if metric.get_name() in metrics_config['METRICS']:
            if metric == AnalyseHOTA:
                metrics_list.append(metric(config=metric_config))
            else:
                metrics_list.append(metric())
    if len(metrics_list) == 0:
        raise Exception('No metrics selected for evaluation')
    results = evaluator.evaluate(dataset_list, metrics_list)
    
    # sequences_with_matrices已经在上面的代码中转换为字符串格式，这里只需要处理None的情况
    if sequences_with_matrices is None:
        sequences_with_matrices = []
    
    # Print analysis results
    _print_analysis_results(results, dataset_list, metrics_list, metrics_config, sequences_with_matrices)

if __name__ == '__main__':
    eval_kitti()