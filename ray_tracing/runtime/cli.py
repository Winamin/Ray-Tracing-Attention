"""Ray Tracing Attention CLI: resident Vulkan chat, profiling, GPU telemetry and session logs."""
from datetime import datetime
from pathlib import Path
import argparse
import json
import math
import sys
import time
import uuid

if __package__:
    from .console import Console, STAGES
    from .formatting import mib, number, rate
    from .session import ChatSession, HELP, MAX_TOKENS
    from .prompt_encoder import LocalPromptEncoder
    from .settings import default_model, available_models, LOCAL, BACKENDS, RT_TREE_MODES, configure_environment, add_rt_operators
    from .resident_runtime import ResidentRuntime
    from .telemetry import EventLog, GpuMonitor
else:
    from console import Console, STAGES
    from formatting import mib, number, rate
    from session import ChatSession, HELP, MAX_TOKENS
    from prompt_encoder import LocalPromptEncoder
    from settings import default_model, available_models, LOCAL, BACKENDS, RT_TREE_MODES, configure_environment, add_rt_operators
    from resident_runtime import ResidentRuntime
    from telemetry import EventLog, GpuMonitor


def bounded_int(value, low, high):
    value = int(value)
    if not low <= value <= high:
        raise argparse.ArgumentTypeError(f"范围 {low}..{high}")
    return value


def positive_int(value):
    return bounded_int(value, 1, MAX_TOKENS)


def parser():
    p = argparse.ArgumentParser(prog="rt-chat", description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--asset", type=Path, default=default_model() / "optical_model.bin")
    p.add_argument("--model", type=Path, help="分词器目录；默认使用 RT 资产目录中的分词器")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--prompt", help="单次提示；- 从 stdin 读取全文")
    source.add_argument("--prompt-file", type=Path, help="读取 UTF-8 提示文件")
    p.add_argument("--system", default="", help="系统提示")
    p.add_argument("--new-tokens", "--max-tokens", type=positive_int, default=MAX_TOKENS)
    p.add_argument("--batch", type=lambda v: bounded_int(v, 1, 64), default=32, help="每次原生请求预算；流式模式逐 token 推送")
    p.add_argument("--capacity", type=lambda v: bounded_int(v, 1, 1048576), default=512,
                   help="历史 Tree 初始槽位；按需扩容并保留完整历史")
    p.add_argument("--prefill-batch", type=int, choices=(32,64,128,256,512,1024), default=512,
                   help="Prefill 并行位置数；按绝对位置批量写入和查询 Tree")
    p.add_argument("--prefill-matrix-rows", type=int, choices=(4,8,16), default=8,
                   help="共享一组量化权重的 token 数")
    p.add_argument("--backend", choices=BACKENDS, default=argparse.SUPPRESS,
                   help="选择 standard（默认）、rt_function 或 shader_tensor（移植自 llama.cpp 的 Vulkan 协作矩阵，可能改变输出）")
    p.add_argument("--attention-backend", choices=("standard","standard_fp32","grouped_rt","grouped_rt_dense","grouped_rt_local","grouped_rt_tc","rt_function"),
                   default=argparse.SUPPRESS, metavar="BACKEND",
                   help="Attention 算法（高级，覆盖 --backend）：standard、grouped_rt* 或 rt_function")
    p.add_argument("--mlp-backend", choices=("standard","rt_transmission","rt_function"),
                   default=argparse.SUPPRESS, metavar="BACKEND",
                   help="MLP 算法（高级，覆盖 --backend）：standard、rt_transmission 或 rt_function")
    p.add_argument("--mantissa", choices=("shader","rt"), default=argparse.SUPPRESS,
                   help="rt_function 尾数计算：shader（默认）或 rt 三角形求交")
    p.add_argument("--rt-fusion", choices=("off","ray","hybrid"), default=argparse.SUPPRESS,
                   help="融合门控和注意力。rt 尾数关闭 FP16 时，ray 用双通道求交树，hybrid 用三输入求交乘积表和 Shader 归约。可能改变输出，默认关闭")
    add_rt_operators(p)
    p.add_argument("--rt-tree", choices=RT_TREE_MODES, default=argparse.SUPPRESS,
                   help="direct 使用求交树，cached 读整数叶表，geometric 通过射线读取几何叶缓存并归约。两种缓存树需要 rt + ray、优化开启、Shader FP16 关闭，可能改变输出")
    p.add_argument("--shader-fp16", action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
                   help="rt_function 的 NVFP4 内积使用 FP16 ALU（需 shaderFloat16）")
    p.add_argument("--optimize", action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
                   help="常驻优化路径（默认开启）；--no-optimize 恢复历史 BLAS 与逐查询计数")
    p.add_argument("--query-stats", action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
                   help="开启 RT 查询计数（性能测量时关闭）")
    p.add_argument("--attention-block", type=int, choices=(128,256,512), default=128,
                   help="每个完整 attention 回执覆盖的历史位置数")
    p.add_argument("--attention-v-members", action=argparse.BooleanOptionalAction, default=False,
                   help="将 RT 代表 V 分发到全部成员维度，默认关闭")
    p.add_argument("--cache", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--profile", action="store_true", help="启用阶段 GPU 时间戳；执行计算路径")
    p.set_defaults(routing="rt_full",aperture=.08)
    p.add_argument("--word-tile", type=int, choices=(8, 16, 32, 64, 128, 256), default=32)
    p.add_argument("--feature-tile", type=int, choices=(8, 16, 32, 64, 128, 256), default=8)
    p.add_argument("--readout-unroll", type=int, choices=(1, 2, 4, 8), default=1)
    p.add_argument("--readout-words", type=int, choices=(4, 8), default=4)
    p.add_argument("--no-stream", action="store_true", help="生成完成后一次输出")
    p.add_argument("--no-live", action="store_true", help="隐藏底部实时状态行")
    output = p.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="每次回复输出一个 JSON 对象")
    output.add_argument("--jsonl", action="store_true", help="输出结构化流式事件")
    p.add_argument("--status-only", action="store_true", help="加载后输出状态和显存明细，再退出")
    p.add_argument("--load", type=Path, help="载入会话")
    p.add_argument("--session", type=Path, help="退出时保存会话的路径")
    p.add_argument("--log", type=Path, help="JSONL 日志路径")
    p.add_argument("--no-log", action="store_true")
    p.add_argument("--sample-interval", type=float, default=.2, help="GPU 传感器采样间隔，秒（至少 0.2）")
    return p


def main(argv=None):
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf8")
    p = parser()
    args = p.parse_args(argv)
    backend = getattr(args, 'backend', 'standard')
    if backend == 'shader_tensor':
        if hasattr(args, 'attention_backend') or hasattr(args, 'mlp_backend'):
            p.error('--backend shader_tensor 同时选择 Attention 和 MLP')
        if hasattr(args, 'rt_fusion'):
            p.error('--backend shader_tensor 不使用 --rt-fusion')
    configure_environment(
        mantissa=getattr(args, "mantissa", None),
        rt_fusion=getattr(args, "rt_fusion", None),
        rt_ops=args.rt_ops,
        rt_tree=getattr(args, "rt_tree", None),
        shader_fp16=getattr(args, "shader_fp16", None),
        optimize=getattr(args, "optimize", None),
        query_stats=getattr(args, "query_stats", None),
    )
    attention_backend = getattr(args, "attention_backend", None)
    mlp_backend = getattr(args, "mlp_backend", None)
    if not math.isfinite(args.sample_interval) or args.sample_interval < .2 or not 0 < args.aperture <= 2:
        p.error("采样间隔至少 0.2 秒；aperture 范围 (0,2]。")
    directory = LOCAL / "sessions" / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6])
    log = EventLog(None if args.no_log else args.log or directory / "events.jsonl")
    session_path = args.session or (log.path.parent / "session.json" if log.path else None)
    console = Console(args)
    monitor = GpuMonitor(args.sample_interval, log)
    native = session = None
    code = 0
    start = time.perf_counter()
    try:
        if not args.asset.is_file():
            models = available_models()
            hint = ("；可用模型：" + "、".join(model.name for model in models)) if models else ""
            raise FileNotFoundError(f"RT 资产不存在：{args.asset}{hint}")
        encoder_dir = args.model or (args.asset.parent if (args.asset.parent / "tokenizer.json").exists() else default_model())
        encoder = LocalPromptEncoder(encoder_dir)
        monitor.start()
        console.start_status(monitor)
        native = ResidentRuntime(args.asset, capacity=args.capacity, cache=args.cache, routing=args.routing,
                                 aperture=args.aperture, word_tile=args.word_tile, feature_tile=args.feature_tile,
                                 readout_unroll=args.readout_unroll, readout_words=args.readout_words,
                                 prefill_batch=args.prefill_batch,matrix_rows=args.prefill_matrix_rows,
                                 attention_backend=attention_backend,attention_block=args.attention_block,mlp_backend=mlp_backend,
                                 attention_v_members=args.attention_v_members, backend=backend)
        session = ChatSession(native, encoder, args, console, monitor, log)
        monitor.progress("idle")
        monitor.sample()
        load_ms = (time.perf_counter()-start)*1000
        log.write("runtime_loaded", load_wall_ms=load_ms, metadata=native.metadata,
                  resources=session.resources, gpu=monitor.snapshot())
        console.event("ready", load_wall_ms=load_ms, metadata=native.metadata, resources=session.resources,
                      log_path=str(log.path) if log.path else None)
        if args.load:
            session.load(args.load)
        if args.status_only:
            session.status(memory=True)
        elif args.prompt is not None or args.prompt_file:
            prompt = (args.prompt_file.read_text(encoding="utf-8-sig") if args.prompt_file else
                      sys.stdin.read() if args.prompt == "-" else args.prompt)
            session.ask(prompt)
        else:
            console.welcome()
            while True:
                try:
                    text = input("你 › " if console.interactive else "")
                except EOFError:
                    break
                if not text.strip():
                    continue
                try:
                    if text.startswith("/"):
                        if not session.command(text, session_path or Path("rt_session.json")):
                            break
                    else:
                        session.ask(text)
                except (ValueError, OSError, argparse.ArgumentTypeError) as error:
                    log.write("command_error", message=str(error))
                    if console.machine:
                        print(json.dumps({"event": "error", "message": str(error)}, ensure_ascii=False), flush=True)
                    else:
                        console.panel("输入提示", [str(error)])
    except KeyboardInterrupt:
        code = 130
        log.write("interrupted")
        console.panel("已停止", ["正在保存会话并关闭 Vulkan worker。"])
    except (OSError, RuntimeError, ValueError) as error:
        code = 1
        log.write("error", message=str(error))
        if console.machine:
            print(json.dumps({"event": "error", "message": str(error)}, ensure_ascii=False), flush=True)
        else:
            console.panel("运行错误", [str(error)])
    finally:
        console.close()
        if session and session_path:
            try:
                session.save(session_path)
            except OSError as error:
                print(f"会话保存失败：{error}", file=sys.stderr)
                code = code or 1
        if native:
            native.close()
        monitor.close()
        log.write("closed", exit_code=code, session_path=str(session_path) if session_path else None)
        log.close()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
