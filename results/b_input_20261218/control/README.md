# 四前端的 U7 与 U12 控制评估

原始实现来自 [experiment/original-u7-u12 的固定提交](https://github.com/chilliiillll/emg2pose_hand2.0/tree/657d89016f3798bf74ddd54534d67fdbe4376827)。control.py 从该版本提取 U7 mix、U12 local 和 transfer 的计算及统计代码，换用本分支各前端配套的 GRU 解码器和独立 Drive 缓存。未微调。模型训练窗口与原 Frozen B 5s 实验有区别，请在本组内比较。

在本分支根目录执行，ORIGINAL 为上述提交的工作树。CACHE 下每个模型目录含 input_metrics.py 生成的 drives 文件夹。先跑 b_match 作为对齐基准。WORK 使用独立输出目录。

```bash
for arm in b_match b_mav_electrode b_electrode b_mav; do
  python results/b_input_20261218/control/control.py "$arm" "$ORIGINAL" "$CACHE/$arm" "$WORK"
done
```

- U7 的 all 行按事件等权。883 对保持和快伸片段共享 120 个供体片段。五档混合系数从 0 到 1，间隔 0.25。strict_up_pct 要求相对保持的目标伸展逐档严格增加。slope_deg 是响应对混合系数的斜率。
- U12 以 48 条接收录制各一个状态为起点。五指 MCP 屈伸各做双向编辑，每方法 480 次，前 100 ms 施加偏移。local 使用当前状态，transfer 使用其余 47 条录制的平均灵敏度。dominant_pct 要求方向正确且目标幅度超过其他四指任一关节。结合 target_deg、other_finger_joint_deg 和 finger_energy_pct 判断串扰。100 ms 为优化时点，200 和 500 ms 为后续响应。
- CPU FP32。各组均核对 P0 清单、权重哈希、接收和供体索引、真实姿态、目标关节及 U12 起点。CSV 的 model 列用前端名标记。原始缓存及录制名未上传。
