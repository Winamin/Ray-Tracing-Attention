"""Inspect, translate and build a model for the resident Vulkan RT runtime."""
import argparse
import json
from pathlib import Path
from .sources import open_source
from .export import export
from .build import add_features, build
from ..runtime.settings import LOCAL, configure_environment, select_model

def main(argv=None):
    p=argparse.ArgumentParser(prog='rt-compile',description=__doc__)
    p.add_argument('source',type=Path,help='GGUF file or Hugging Face safetensors directory')
    p.add_argument('--output',type=Path);p.add_argument('--inspect',action='store_true');p.add_argument('--no-build',action='store_true');p.add_argument('--activate',action='store_true');p.add_argument('--fp16',action='store_true',help='resolve quantized coefficients to F16 at export time (distinct from --shader-fp16)');p.add_argument('--fp16-scope',choices=('all','recurrent_ffn','ffn','ffn_word','geometry'),default='all')
    add_features(p)
    args=p.parse_args(argv)
    if args.backend == 'shader_tensor' and args.rt_fusion is not None:
        p.error('--backend shader_tensor does not use --rt-fusion')
    configure_environment(mantissa=args.mantissa,rt_fusion=args.rt_fusion,rt_tree=args.rt_tree,rt_ops=args.rt_ops,
                          shader_fp16=args.shader_fp16,optimize=args.optimize)
    src=open_source(args.source)
    if args.inspect:print(json.dumps(src.spec.to_dict(),ensure_ascii=False,indent=2));return
    destination=args.output or LOCAL/'models'/args.source.stem
    if (destination/'optical_model.bin').exists():p.error(f'{destination} already contains a compiled model; choose a new output directory')
    asset,metadata=export(src,destination,cast_fp16=args.fp16,cast_scope=args.fp16_scope)
    worker=build(src.spec,backend=args.backend) if not args.no_build else None
    if args.activate:select_model(destination)
    print(json.dumps({'asset':str(asset.resolve()),'worker':str(worker) if worker else None,'coefficient_bytes':metadata['parameter_bytes']},ensure_ascii=False))

if __name__=='__main__':main()
