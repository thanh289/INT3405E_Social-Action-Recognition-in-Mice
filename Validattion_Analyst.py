import polars as pl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def detailed_error_analysis(solution_df, submission_df, title_prefix=""):

    print(f"--- {title_prefix} DETAILED ERROR ANALYSIS ---")
    
    # Chuyển đổi sang Polars
    sol_pl = pl.DataFrame(solution_df)
    sub_pl = pl.DataFrame(submission_df)
    
    # Tạo 'label_key' cho solution: video_id_agent_id_target_id_action
    sol_pl = sol_pl.with_columns(
        pl.concat_str(
            [
                pl.col('video_id').cast(pl.Utf8),
                pl.col('agent_id').cast(pl.Utf8),
                pl.col('target_id').cast(pl.Utf8),
                pl.col('action'),
            ],
            separator='_',
        ).alias('label_key')
    )
    
    # Tạo 'prediction_key' cho submission: video_id_agent_id_target_id_action
    sub_pl = sub_pl.with_columns(
        pl.concat_str(
            [
                pl.col('video_id').cast(pl.Utf8),
                pl.col('agent_id').cast(pl.Utf8),
                pl.col('target_id').cast(pl.Utf8),
                pl.col('action'),
            ],
            separator='_',
        ).alias('prediction_key')
    )

    # Phân tích lỗi theo từng Lab
    print("\n[1] Cross-lab Performance Breakdown:")
    
    labs = sol_pl['lab_id'].unique().to_list()
    lab_metrics = []
    
    for lab in labs:
        # Lọc dữ liệu của Lab hiện tại (đã có label_key)
        lab_sol = sol_pl.filter(pl.col('lab_id') == lab)
        
        # Lấy danh sách video của lab này để lọc submission tương ứng
        lab_vid = lab_sol['video_id'].unique()
        lab_sub = sub_pl.filter(pl.col('video_id').is_in(lab_vid))
        
        if len(lab_sub) == 0:
            score = 0.0
        else:
            # Gọi hàm single_lab_f1 (lúc này input đã đúng chuẩn có key)
            try:
                score = single_lab_f1(lab_sol, lab_sub)
            except Exception as e:
                print(f"Warning: Error calculating score for lab {lab}: {e}")
                score = 0.0
        
        lab_metrics.append({'lab_id': lab, 'f1_score': score, 'n_videos': len(lab_vid)})
    
    lab_df = pd.DataFrame(lab_metrics).sort_values('f1_score')
    print(lab_df.to_string(index=False))
    
    if not lab_df.empty:
        worst_lab = lab_df.iloc[0]
        print(f"\n>>> Weakest Domain: {worst_lab['lab_id']} (F1: {worst_lab['f1_score']:.4f})")

    # CONFUSION MATRIX
    print("\n[2] Behavior-level Confusion Matrix & Error Types:")
    
    # Lấy danh sách tất cả các behaviors
    all_actions = sorted(list(set(solution_df.action.unique()) | set(submission_df.action.unique())))
    action_to_idx = {a: i for i, a in enumerate(all_actions)}
    
    # Merge để tìm overlap
    merged = pd.merge(
        solution_df[['video_id', 'agent_id', 'target_id', 'action', 'start_frame', 'stop_frame']],
        submission_df[['video_id', 'agent_id', 'target_id', 'action', 'start_frame', 'stop_frame']],
        on=['video_id', 'agent_id', 'target_id'],
        how='inner', suffixes=('_gt', '_pred')
    )
    
    # Tính toán overlap frames
    merged['start_overlap'] = merged[['start_frame_gt', 'start_frame_pred']].max(axis=1)
    merged['stop_overlap'] = merged[['stop_frame_gt', 'stop_frame_pred']].min(axis=1)
    merged['overlap_len'] = merged['stop_overlap'] - merged['start_overlap']
    
    valid_overlaps = merged[merged['overlap_len'] > 0].copy()
    
    if len(valid_overlaps) > 0:
        cm = np.zeros((len(all_actions), len(all_actions)), dtype=int)
        
        for _, row in valid_overlaps.iterrows():
            i_gt = action_to_idx[row['action_gt']]
            i_pred = action_to_idx[row['action_pred']]
            cm[i_gt, i_pred] += row['overlap_len']
            
        # Chuẩn hóa CM
        row_sums = cm.sum(axis=1)[:, np.newaxis]
        with np.errstate(divide='ignore', invalid='ignore'):
            cm_norm = cm.astype('float') / row_sums
        cm_norm = np.nan_to_num(cm_norm) 

        # Vẽ Plot
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm_norm, annot=True, fmt='.2f', xticklabels=all_actions, yticklabels=all_actions, cmap='Blues')
        plt.title('Normalized Confusion Matrix (Frame-based overlap)')
        plt.ylabel('True Action')
        plt.xlabel('Predicted Action')
        plt.show()
    else:
        print("No overlapping predictions found to generate Confusion Matrix.")

    # BOUNDARY PRECISION
    print("\n[3] Boundary Precision Analysis:")
    
    if len(valid_overlaps) > 0:
        tps = valid_overlaps[valid_overlaps['action_gt'] == valid_overlaps['action_pred']].copy()
        
        if len(tps) > 0:
            tps['start_diff'] = (tps['start_frame_pred'] - tps['start_frame_gt']).abs()
            tps['stop_diff'] = (tps['stop_frame_pred'] - tps['stop_frame_gt']).abs()
            
            precision_start = (tps['start_diff'] <= 5).mean() * 100
            precision_stop = (tps['stop_diff'] <= 5).mean() * 100
            mae_start = tps['start_diff'].mean()
            mae_stop = tps['stop_diff'].mean()
            
            print(f"  - Start Boundary Precision (<= 5 frames): {precision_start:.2f}% (MAE: {mae_start:.2f} frames)")
            print(f"  - Stop Boundary Precision  (<= 5 frames): {precision_stop:.2f}% (MAE: {mae_stop:.2f} frames)")
            
            if precision_start < 50 or precision_stop < 50:
                print("  >>> SUGGESTION: Apply post-processing (dilation/erosion).")
        else:
            print("  No True Positives found to analyze boundaries.")
    else:
        print("  No overlaps found.")

if CFG.mode == 'validate':
    detailed_error_analysis(solution, submission_robust, title_prefix="VALIDATION")