
import os
import numpy as np
from scipy.optimize import linear_sum_assignment
from ._base_metric import _BaseMetric
from .. import _timing


class HOTA(_BaseMetric):
    """Class which implements the HOTA metrics with analysis.
    See: https://link.springer.com/article/10.1007/s11263-020-01375-2
    """

    def __init__(self, config=None):
        super().__init__()
        self.plottable = True
        self.array_labels = np.arange(0.05, 0.99, 0.05)
        self.integer_array_fields = ['HOTA_TP', 'HOTA_FN', 'HOTA_FP']
        self.float_array_fields = ['HOTA', 'DetA', 'AssA', 'DetRe', 'DetPr', 'AssRe', 'AssPr', 'LocA', 'RHOTA']
        self.float_fields = ['HOTA(0)', 'LocA(0)', 'HOTALocA(0)']
        self.fields = self.float_array_fields + self.integer_array_fields + self.float_fields
        self.summary_fields = self.float_array_fields + self.float_fields
        self.enable_analysis = True  # Enable analysis by default
        # Sequences that need detailed matching matrices (format: ["0001", "0002", ...])
        # If None or empty, no sequences will record matching matrices
        self.sequences_with_matrices = getattr(config, 'sequences_with_matrices', None) if config else None

    @_timing.time
    def eval_sequence(self, data):
        """Calculates the HOTA metrics for one sequence"""

        # Initialise results
        res = {}
        for field in self.float_array_fields + self.integer_array_fields:
            res[field] = np.zeros((len(self.array_labels)), dtype=np.float)
        for field in self.float_fields:
            res[field] = 0

        # Return result quickly if tracker or gt sequence is empty
        if data['num_tracker_dets'] == 0:
            res['HOTA_FN'] = data['num_gt_dets'] * np.ones((len(self.array_labels)), dtype=np.float)
            res['LocA'] = np.ones((len(self.array_labels)), dtype=np.float)
            res['LocA(0)'] = 1.0
            return res
        if data['num_gt_dets'] == 0:
            res['HOTA_FP'] = data['num_tracker_dets'] * np.ones((len(self.array_labels)), dtype=np.float)
            res['LocA'] = np.ones((len(self.array_labels)), dtype=np.float)
            res['LocA(0)'] = 1.0
            return res

        # Variables counting global association
        potential_matches_count = np.zeros((data['num_gt_ids'], data['num_tracker_ids']))
        gt_id_count = np.zeros((data['num_gt_ids'], 1))
        tracker_id_count = np.zeros((1, data['num_tracker_ids']))

        # First loop through each timestep and accumulate global track information.
        for t, (gt_ids_t, tracker_ids_t) in enumerate(zip(data['gt_ids'], data['tracker_ids'])):
            # Count the potential matches between ids in each timestep
            # These are normalised, weighted by the match similarity.
            similarity = data['similarity_scores'][t]
            sim_iou_denom = similarity.sum(0)[np.newaxis, :] + similarity.sum(1)[:, np.newaxis] - similarity
            sim_iou = np.zeros_like(similarity)
            sim_iou_mask = sim_iou_denom > 0 + np.finfo('float').eps
            sim_iou[sim_iou_mask] = similarity[sim_iou_mask] / sim_iou_denom[sim_iou_mask]
            potential_matches_count[gt_ids_t[:, np.newaxis], tracker_ids_t[np.newaxis, :]] += sim_iou

            # Calculate the total number of dets for each gt_id and tracker_id.
            gt_id_count[gt_ids_t] += 1
            tracker_id_count[0, tracker_ids_t] += 1

        # Calculate overall jaccard alignment score (before unique matching) between IDs
        global_alignment_score = potential_matches_count / (gt_id_count + tracker_id_count - potential_matches_count)
        matches_counts = [np.zeros_like(potential_matches_count) for _ in self.array_labels]

        # Calculate scores for each timestep
        for t, (gt_ids_t, tracker_ids_t) in enumerate(zip(data['gt_ids'], data['tracker_ids'])):
            # Deal with the case that there are no gt_det/tracker_det in a timestep.
            if len(gt_ids_t) == 0:
                for a, alpha in enumerate(self.array_labels):
                    res['HOTA_FP'][a] += len(tracker_ids_t)
                continue
            if len(tracker_ids_t) == 0:
                for a, alpha in enumerate(self.array_labels):
                    res['HOTA_FN'][a] += len(gt_ids_t)
                continue

            # Get matching scores between pairs of dets for optimizing HOTA
            similarity = data['similarity_scores'][t]
            score_mat = global_alignment_score[gt_ids_t[:, np.newaxis], tracker_ids_t[np.newaxis, :]] * similarity

            # Hungarian algorithm to find best matches
            match_rows, match_cols = linear_sum_assignment(-score_mat)

            # Calculate and accumulate basic statistics
            for a, alpha in enumerate(self.array_labels):
                actually_matched_mask = similarity[match_rows, match_cols] >= alpha - np.finfo('float').eps
                alpha_match_rows = match_rows[actually_matched_mask]
                alpha_match_cols = match_cols[actually_matched_mask]
                num_matches = len(alpha_match_rows)
                res['HOTA_TP'][a] += num_matches
                res['HOTA_FN'][a] += len(gt_ids_t) - num_matches
                res['HOTA_FP'][a] += len(tracker_ids_t) - num_matches
                if num_matches > 0:
                    res['LocA'][a] += sum(similarity[alpha_match_rows, alpha_match_cols])
                    matches_counts[a][gt_ids_t[alpha_match_rows], tracker_ids_t[alpha_match_cols]] += 1

        # Calculate association scores (AssA, AssRe, AssPr) for the alpha value.
        # First calculate scores per gt_id/tracker_id combo and then average over the number of detections.
        for a, alpha in enumerate(self.array_labels):
            matches_count = matches_counts[a]
            ass_a = matches_count / np.maximum(1, gt_id_count + tracker_id_count - matches_count)
            res['AssA'][a] = np.sum(matches_count * ass_a) / np.maximum(1, res['HOTA_TP'][a])
            ass_re = matches_count / np.maximum(1, gt_id_count)
            res['AssRe'][a] = np.sum(matches_count * ass_re) / np.maximum(1, res['HOTA_TP'][a])
            ass_pr = matches_count / np.maximum(1, tracker_id_count)
            res['AssPr'][a] = np.sum(matches_count * ass_pr) / np.maximum(1, res['HOTA_TP'][a])

        # Calculate final scores
        res['LocA'] = np.maximum(1e-10, res['LocA']) / np.maximum(1e-10, res['HOTA_TP'])
        res = self._compute_final_fields(res)
        
        # Perform analysis if enabled
        if self.enable_analysis:
            # Get sequence number from data if available, otherwise None
            seq_key = data.get('seq', None)
            res['track_analysis'] = self._analyze_tracks(data, matches_counts, gt_id_count, tracker_id_count, global_alignment_score, seq_key)
        
        return res

    def combine_sequences(self, all_res):
        """Combines metrics across all sequences"""
        res = {}
        for field in self.integer_array_fields:
            res[field] = self._combine_sum(all_res, field)
        for field in ['AssRe', 'AssPr', 'AssA']:
            res[field] = self._combine_weighted_av(all_res, field, res, weight_field='HOTA_TP')
        loca_weighted_sum = sum([all_res[k]['LocA'] * all_res[k]['HOTA_TP'] for k in all_res.keys()])
        res['LocA'] = np.maximum(1e-10, loca_weighted_sum) / np.maximum(1e-10, res['HOTA_TP'])
        res = self._compute_final_fields(res)
        return res

    def combine_classes_class_averaged(self, all_res, ignore_empty_classes=False):
        """Combines metrics across all classes by averaging over the class values.
        If 'ignore_empty_classes' is True, then it only sums over classes with at least one gt or predicted detection.
        """
        res = {}
        for field in self.integer_array_fields:
            if ignore_empty_classes:
                res[field] = self._combine_sum(
                    {k: v for k, v in all_res.items()
                     if (v['HOTA_TP'] + v['HOTA_FN'] + v['HOTA_FP'] > 0 + np.finfo('float').eps).any()}, field)
            else:
                res[field] = self._combine_sum({k: v for k, v in all_res.items()}, field)

        for field in self.float_fields + self.float_array_fields:
            if ignore_empty_classes:
                res[field] = np.mean([v[field] for v in all_res.values() if
                                      (v['HOTA_TP'] + v['HOTA_FN'] + v['HOTA_FP'] > 0 + np.finfo('float').eps).any()],
                                     axis=0)
            else:
                res[field] = np.mean([v[field] for v in all_res.values()], axis=0)
        return res

    def combine_classes_det_averaged(self, all_res):
        """Combines metrics across all classes by averaging over the detection values"""
        res = {}
        for field in self.integer_array_fields:
            res[field] = self._combine_sum(all_res, field)
        for field in ['AssRe', 'AssPr', 'AssA']:
            res[field] = self._combine_weighted_av(all_res, field, res, weight_field='HOTA_TP')
        loca_weighted_sum = sum([all_res[k]['LocA'] * all_res[k]['HOTA_TP'] for k in all_res.keys()])
        res['LocA'] = np.maximum(1e-10, loca_weighted_sum) / np.maximum(1e-10, res['HOTA_TP'])
        res = self._compute_final_fields(res)
        return res

    def _analyze_tracks(self, data, matches_counts, gt_id_count, tracker_id_count, global_alignment_score, seq_key=None):
        """
        分析每个GT轨迹ID对HOTA的影响，找出影响最大的3个轨迹ID及其问题原因
        seq_key: 序列号（如"0001", "0002"），用于判断是否需要记录匹配矩阵
        """
        alpha_idx = 0  # 使用alpha=0.05进行分析
        matches_count = matches_counts[alpha_idx]
        
        # 获取原始GT ID映射信息
        new_to_original_gt_id_map = data.get('new_to_original_gt_id_map', {})
        original_gt_id_frame_count = data.get('original_gt_id_frame_count', {})
        
        # 为每个GT ID计算指标
        gt_track_analysis = []
        
        for gt_id in range(data['num_gt_ids']):
            gt_det_count = int(gt_id_count[gt_id, 0])
            if gt_det_count == 0:
                continue
            
            # 获取原始GT ID和原始帧数
            original_gt_id = new_to_original_gt_id_map.get(gt_id, gt_id)
            original_frame_count = original_gt_id_frame_count.get(original_gt_id, gt_det_count)
            
            # 计算该GT ID的匹配情况（基于matches_count）
            matches_for_gt = matches_count[gt_id, :]
            total_matches_for_gt = int(np.sum(matches_for_gt))
            
            # 统计每帧的匹配情况以获取详细信息
            matched_tracker_ids = []
            matched_similarities = []
            total_matched = 0
            avg_similarity = 0.0
            id_switches = 0
            last_matched_tracker_id = -1
            
            for t, (gt_ids_t, tracker_ids_t) in enumerate(zip(data['gt_ids'], data['tracker_ids'])):
                if gt_id not in gt_ids_t:
                    continue
                
                # 获取该帧的匹配结果
                similarity = data['similarity_scores'][t]
                score_mat = global_alignment_score[gt_ids_t[:, np.newaxis], tracker_ids_t[np.newaxis, :]] * similarity
                match_rows, match_cols = linear_sum_assignment(-score_mat)
                
                # 找到该GT ID对应的匹配
                for mr, mc in zip(match_rows, match_cols):
                    if gt_ids_t[mr] == gt_id:
                        if similarity[mr, mc] >= self.array_labels[alpha_idx] - np.finfo('float').eps:
                            matched_tracker_id = tracker_ids_t[mc]
                            matched_tracker_ids.append(matched_tracker_id)
                            matched_similarities.append(similarity[mr, mc])
                            total_matched += 1
                            avg_similarity += similarity[mr, mc]
                            
                            # 检测ID切换
                            if last_matched_tracker_id != -1 and last_matched_tracker_id != matched_tracker_id:
                                id_switches += 1
                            last_matched_tracker_id = matched_tracker_id
                        break
            
            if total_matched > 0:
                avg_similarity = avg_similarity / total_matched
            else:
                avg_similarity = 0.0
            
            # 使用matches_count中的total_matches_for_gt作为更准确的匹配数
            if total_matches_for_gt > 0:
                total_matched = total_matches_for_gt
            
            # 计算关联准确度
            if total_matches_for_gt > 0:
                ass_a_per_id = matches_for_gt / np.maximum(1, gt_id_count[gt_id, 0] + tracker_id_count[0, :] - matches_for_gt)
                ass_a_score = np.sum(matches_for_gt * ass_a_per_id) / np.maximum(1, gt_id_count[gt_id, 0])
            else:
                ass_a_score = 0.0
            
            # 计算检测准确度贡献
            det_re = total_matched / max(1, gt_det_count)
            det_pr = total_matched / max(1, total_matched + (gt_det_count - total_matched))
            det_a = total_matched / max(1, gt_det_count + (gt_det_count - total_matched))
            
            # 计算HOTA贡献（简化版本，基于该ID的DetA和AssA）
            hota_contribution = np.sqrt(det_a * ass_a_score) if det_a > 0 and ass_a_score > 0 else 0.0
            
            # 分析问题原因
            issues = []
            
            # 1. 检测框位置不对（LocA低）
            if avg_similarity < 0.7:
                issues.append(f"检测框位置偏差大(平均相似度: {avg_similarity:.3f})")
            
            # 2. ID中断（匹配率低）
            match_rate = total_matched / max(1, gt_det_count)
            if match_rate < 0.5:
                issues.append(f"ID中断严重(匹配率: {match_rate:.2%})")
            elif match_rate < 0.8:
                issues.append(f"ID部分中断(匹配率: {match_rate:.2%})")
            
            # 3. ID错误（ID切换多）
            if id_switches > 0:
                issues.append(f"ID切换频繁(切换次数: {id_switches})")
            
            # 4. 匹配错误（关联准确度低）
            if ass_a_score < 0.5:
                issues.append(f"关联匹配错误(AssA: {ass_a_score:.3f})")
            
            # 5. 未匹配
            if total_matched == 0:
                issues.append("完全未匹配")
            
            # 6. 匹配到多个tracker ID（ID分散）
            unique_tracker_ids = len(set(matched_tracker_ids)) if len(matched_tracker_ids) > 0 else 0
            if unique_tracker_ids > 1 and total_matched > 0:
                issues.append(f"匹配到多个tracker ID({unique_tracker_ids}个)")
            
            gt_track_analysis.append({
                'gt_id': gt_id,  # 新ID（用于内部计算）
                'original_gt_id': original_gt_id,  # 原始GT文件中的ID
                'gt_det_count': gt_det_count,  # 过滤后的检测数（用于计算）
                'original_frame_count': original_frame_count,  # 原始GT文件中的帧数
                'total_matched': total_matched,
                'match_rate': match_rate,
                'avg_similarity': avg_similarity,
                'id_switches': id_switches,
                'ass_a_score': ass_a_score,
                'det_a': det_a,
                'hota_contribution': hota_contribution,
                'issues': issues,
                'matched_tracker_ids': list(set(matched_tracker_ids)) if len(matched_tracker_ids) > 0 else []
            })
        
        # 按HOTA贡献排序，找出影响最大的3个（贡献最低的，即问题最严重的）
        gt_track_analysis.sort(key=lambda x: x['hota_contribution'])
        top_3_worst = gt_track_analysis[:3]
        
        # 判断是否需要记录匹配矩阵
        # 如果sequences_with_matrices不为None且不为空，且当前序列在列表中，则记录匹配矩阵
        should_record_matrices = False
        if self.sequences_with_matrices is not None and len(self.sequences_with_matrices) > 0:
            if seq_key is not None and seq_key in self.sequences_with_matrices:
                should_record_matrices = True
        
        # 为top_3轨迹记录每一帧的匹配矩阵（仅在需要时）
        if should_record_matrices:
            top_3_gt_ids = [track['gt_id'] for track in top_3_worst]
            
            # 记录每个top_3轨迹在每一帧的匹配矩阵
            for track_info in top_3_worst:
                gt_id = track_info['gt_id']
                frame_matrices = []
                
                # 遍历每一帧，记录匹配矩阵
                for t, (gt_ids_t, tracker_ids_t) in enumerate(zip(data['gt_ids'], data['tracker_ids'])):
                    # 只记录该GT ID存在的帧
                    if gt_id not in gt_ids_t:
                        continue
                    
                    # 计算该帧的匹配矩阵
                    similarity = data['similarity_scores'][t]
                    score_mat = global_alignment_score[gt_ids_t[:, np.newaxis], tracker_ids_t[np.newaxis, :]] * similarity
                    
                    # 记录匹配矩阵信息
                    frame_matrix = {
                        'frame': t,
                        'gt_ids': gt_ids_t.tolist(),
                        'tracker_ids': tracker_ids_t.tolist(),
                        'score_matrix': score_mat.tolist()  # 转换为列表以便序列化
                    }
                    frame_matrices.append(frame_matrix)
                
                track_info['frame_matrices'] = frame_matrices
        else:
            # 不需要记录匹配矩阵时，设置为空列表
            for track_info in top_3_worst:
                track_info['frame_matrices'] = []
        
        return {
            'top_3_worst_tracks': top_3_worst,
            'all_tracks': gt_track_analysis
        }
    
    @staticmethod
    def _compute_final_fields(res):
        """Calculate sub-metric ('field') values which only depend on other sub-metric values.
        This function is used both for both per-sequence calculation, and in combining values across sequences.
        """
        res['DetRe'] = res['HOTA_TP'] / np.maximum(1, res['HOTA_TP'] + res['HOTA_FN'])
        res['DetPr'] = res['HOTA_TP'] / np.maximum(1, res['HOTA_TP'] + res['HOTA_FP'])
        res['DetA'] = res['HOTA_TP'] / np.maximum(1, res['HOTA_TP'] + res['HOTA_FN'] + res['HOTA_FP'])
        res['HOTA'] = np.sqrt(res['DetA'] * res['AssA'])
        res['RHOTA'] = np.sqrt(res['DetRe'] * res['AssA'])

        res['HOTA(0)'] = res['HOTA'][0]
        res['LocA(0)'] = res['LocA'][0]
        res['HOTALocA(0)'] = res['HOTA(0)']*res['LocA(0)']
        return res

    def plot_single_tracker_results(self, table_res, tracker, cls, output_folder):
        """Create plot of results"""

        # Only loaded when run to reduce minimum requirements
        from matplotlib import pyplot as plt

        res = table_res['COMBINED_SEQ']
        styles_to_plot = ['r', 'b', 'g', 'b--', 'b:', 'g--', 'g:', 'm']
        for name, style in zip(self.float_array_fields, styles_to_plot):
            plt.plot(self.array_labels, res[name], style)
        plt.xlabel('alpha')
        plt.ylabel('score')
        plt.title(tracker + ' - ' + cls)
        plt.axis([0, 1, 0, 1])
        legend = []
        for name in self.float_array_fields:
            legend += [name + ' (' + str(np.round(np.mean(res[name]), 2)) + ')']
        plt.legend(legend, loc='lower left')
        out_file = os.path.join(output_folder, cls + '_plot.pdf')
        os.makedirs(os.path.dirname(out_file), exist_ok=True)
        plt.savefig(out_file)
        plt.savefig(out_file.replace('.pdf', '.png'))
        plt.clf()
