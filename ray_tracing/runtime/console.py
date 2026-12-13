"""Terminal rendering for interactive and machine-readable chat sessions."""
import json
import sys
import threading

if __package__:
    from .formatting import mib, number
    from .terminal_status import TerminalStatus
else:
    from formatting import mib, number
    from terminal_status import TerminalStatus


STAGES = {"projection_geometry": "投影 / 几何", "bvh_update": "BVH 增量更新",
          "lens_history_trace": "透镜 / 历史 RT 查询", "coordinate_restore": "高维坐标恢复",
          "detector": "探测器", "output_mlp": "输出 / Ray Tracing MLP", "vocabulary": "词表总计",
          "vocabulary_rt": "  词表 RT 查询", "vocabulary_coefficients": "  词表系数探测",
          "vocabulary_reduce": "  词表归约"}


class Console:
    def __init__(self, args):
        self.args = args
        self.machine = args.json or args.jsonl
        self.interactive = not self.machine and sys.stdin.isatty()
        self.lock = threading.RLock()
        self.footer = None

    def start_status(self, monitor):
        if self.interactive and not self.args.no_live:
            self.footer = TerminalStatus(monitor, self.lock)
            self.footer.start()

    def close(self):
        if self.footer:
            self.footer.close()

    def welcome(self):
        if self.interactive:
            with self.lock:
                print("\n  RT Chat\n  /fx 查看性能 · /help 帮助\n", flush=True)

    def begin_reply(self):
        if self.interactive:
            with self.lock:
                print("\nRT › ", end="", flush=True)

    def panel(self, title, rows):
        if self.machine:
            return
        with self.lock:
            print(f"\n── {title} ──", file=sys.stderr)
            for row in rows:
                print(row, file=sys.stderr)
            sys.stderr.flush()

    def event(self, event, **data):
        if self.args.jsonl:
            with self.lock:
                print(json.dumps({"event": event, **data}, ensure_ascii=False, allow_nan=False), flush=True)

    def chunk(self, text, ids):
        self.event("tokens", text=text, ids=ids)
        if not self.machine and not self.args.no_stream:
            with self.lock:
                print(text, end="", flush=True)
        if self.footer:
            self.footer.draw()

    def reply(self, report):
        if self.args.json:
            print(json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)
        elif self.args.jsonl:
            self.event("reply", **report)
        else:
            with self.lock:
                if self.args.no_stream:
                    print(report["text"], end="", flush=True)
                spacing = "" if report["text"].endswith("\n\n") else "\n" if report["text"].endswith("\n") else "\n\n"
                print(spacing, end="", flush=True)

    def performance(self, report):
        if self.machine:
            return
        speed = report["speed"]
        rows = [f"{report['tokens']} token · {report['finish_reason']} · "
                    f"普通 GPU {number(speed['compute_gpu_tps'], ' t/s')} · "
                    f"缓存 GPU {number(speed['cache_gpu_tps'], ' t/s')}",
                    f"生成 {number(speed['generation_wall_tps'], ' t/s')} · "
                    f"请求端到端 {number(speed['request_tps'], ' t/s')} · "
                    f"首批 {number(report['first_batch_ms'], ' ms')} · 首文字 {number(report['first_text_ms'], ' ms')}",
                    f"Prefill GPU {number(report['prefill'].get('prefill_gpu_ms'), ' ms')} · "
                    f"生成 GPU {report['generation_gpu_ms']:.3f} ms · 请求 {report['request_wall_ms']:.2f} ms",
                    f"窗口 {report['input_used_tokens']}/{report['capacity']} · 截断 {report['input_truncated_tokens']} · "
                    f"前缀复用 {report['prefill'].get('cached_prefix_tokens', 0)} token · "
                    f"回复缓存 {report['cached_tokens']} token / {report['reply_cache_hits']} 批次",
                    f"RT 回执：MLP {report['rt']['mlp_feature_hits']:,}/{report['rt']['mlp_possible_features']:,} · "
                    f"词表 {report['rt']['vocabulary_hits']:,} · 缓存树命中 {report['rt']['tree_cache_hits']:,}",
                    f"提交 / 等待 {report['submissions']}/{report['waits']} · "
                    f"设备分配 {mib(report['resources']['device_allocation_bytes'])} · "
                    f"本轮增量 {mib(report['device_growth_bytes'])}"]
        if report.get('rt_query_gpu_ms') is not None:
            rows.append(f"RT 阶段 GPU {report['rt_query_gpu_ms']:.3f} ms · 阶段占时 "
                        f"{report['rt_query_gpu_ms']/report['generation_gpu_ms']*100:.2f}%")
        if 'mlp_route_cached_rows' in report['rt']:
            rows.append(f"MLP 固定表面回执：同批共享 {report['rt']['mlp_route_cached_rows']:,} 行 · "
                        f"RT 查询组 {report['rt']['mlp_route_rt_rows']:,} 组")
        if (cache := report.get('cache')) and cache['capacity']:
            rows.append(f"光路缓存 {cache['nodes']:,}/{cache['capacity']:,} 节点 · 命中后每 token 一条查询光线")
            if cache['state_recovery_tokens'] or cache['checkpoint_restores']:
                rows.append(f"缓存状态恢复 {cache['state_recovery_gpu_ms']:.3f} ms · "
                            f"检查点 {cache['checkpoint_restores']} 次 · {cache['state_recovery_tokens']} token")
        if 'history_cache_boundaries' in report['resources']:
            history = report['prefill']
            rows.append(f"共享历史 BVH {report['resources']['history_cache_boundaries']} 个边界 · "
                        f"接入 {history.get('history_shared_blocks', 0)} 个历史块 · "
                        f"新增计算 {history.get('prefill_computed_tokens', 0)} token · "
                        f"查询 {history.get('history_lookup_rays', 0)} 条光线")
            rows.append(f"共享边界状态 {mib(report['resources']['history_boundary_state_bytes'])} · "
                        f"共享光路块 {mib(report['resources']['history_shared_block_bytes'])}")
        self.panel("本轮性能", rows)
        if report["profile_gpu_ms"]:
            self.panel("GPU 阶段计时（词表子项包含在词表总计内）", [
                f"{label:18} {value:9.3f} ms  {value / report['generation_gpu_ms'] * 100:5.1f}%"
                for key, label in STAGES.items() if (value := report["profile_gpu_ms"].get(key)) is not None
                and report["generation_gpu_ms"] > 0])
