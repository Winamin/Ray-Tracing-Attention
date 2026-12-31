"""Build one shared shader implementation for a versioned model specification."""
from pathlib import Path
import argparse
import json
import hashlib
import os
import shutil
import subprocess
import re
from .spec import asset_spec
from ..runtime.settings import RT_OPERATORS, rt_operators, add_rt_operators, LOCAL, BACKENDS, FUSION_MODES, RT_TREE_MODES, configure_environment, environment, flag, fusion_mode, mantissa_backend as mantissa_setting

NATIVE=Path(__file__).resolve().parents[1]/'native'

def cache_root():
    """Worker build and SPIR-V cache root under RT_HOME."""
    return LOCAL/'build'

def local_tool(name):
    """Find a bundled tool under RT_HOME/tools/glslang for this platform, else its PATH name."""
    suffix='.exe' if os.name=='nt' else ''
    for relative in ('tools/glslang/bin','tools/glslang/mingw64/bin'):
        candidate=LOCAL/relative/(name+suffix)
        if candidate.exists():return str(candidate)
    return name

def _is_link(path):
    if path.is_symlink():return True
    is_junction=getattr(path,'is_junction',None)
    if is_junction is not None:
        try:return is_junction()
        except OSError:return False
    if os.name=='nt':
        try:return path.lstat().st_reparse_tag in (0xA0000003,0xA000000C)
        except (OSError,AttributeError):return False
    return False

def _remove_entry(path):
    """Delete one cache entry without recursing through symlinks or junctions."""
    try:
        if _is_link(path):
            try:path.unlink()
            except OSError:path.rmdir()
        elif path.is_dir():shutil.rmtree(path)
        else:path.unlink()
        return True
    except OSError:
        return False

def _complete_build(entry):
    """Match build(): a reusable directory has the worker executable and a full 64-hex key marker."""
    if _is_link(entry) or not entry.is_dir():return False
    executable=entry/('rt_optical_resident.exe' if os.name=='nt' else 'rt_optical_resident')
    if not executable.is_file():return False
    try:key=(entry/'complete').read_text(encoding='utf8').strip()
    except (OSError,UnicodeDecodeError):return False
    return bool(re.fullmatch(r'[0-9a-f]{64}',key))

def _inside(path, root):
    try:path.relative_to(root);return True
    except ValueError:return False

def clean_cache(keep=0, *, cache=None):
    """Remove cached workers and SPIR-V modules, retaining the `keep` newest complete builds."""
    if keep<0:raise ValueError('keep must be zero or positive')
    cache=cache_root() if cache is None else Path(cache)
    summary={'builds_removed':0,'builds_kept':0,'shaders_removed':0,'shaders_kept':0,'skipped':0}
    if not cache.is_dir():return summary
    try:entries=list(cache.iterdir())
    except OSError:summary['skipped']+=1;return summary
    shader_cache=cache/'shader-cache'
    complete=[]
    for entry in entries:
        if entry.name=='shader-cache':continue
        if _complete_build(entry):complete.append(entry)
        elif _remove_entry(entry):summary['builds_removed']+=1
        else:summary['skipped']+=1
    def marker_time(entry):
        try:return ((entry/'complete').stat().st_mtime,entry.name)
        except OSError:return (0.0,entry.name)
    complete.sort(key=marker_time,reverse=True)
    kept,removed=complete[:keep],complete[keep:]
    survivors=list(kept)
    for entry in removed:
        if _remove_entry(entry):summary['builds_removed']+=1
        else:summary['skipped']+=1;survivors.append(entry)
    summary['builds_kept']=len(kept)
    referenced=set()
    for entry in survivors:
        for module in entry.glob('*.spv'):
            try:referenced.add(hashlib.sha256(module.read_bytes()).hexdigest())
            except OSError:pass
    if _is_link(shader_cache):
        summary['skipped']+=1
    elif _inside(shader_cache.resolve(),cache.resolve()) and shader_cache.is_dir():
        try:modules=list(shader_cache.iterdir())
        except OSError:modules=[];summary['skipped']+=1
        for entry in modules:
            keep_module=False
            if entry.is_file() and not _is_link(entry) and entry.suffix=='.spv':
                try:keep_module=hashlib.sha256(entry.read_bytes()).hexdigest() in referenced
                except OSError:pass
            if keep_module:summary['shaders_kept']+=1
            elif _remove_entry(entry):summary['shaders_removed']+=1
            else:summary['skipped']+=1
    return summary

def build(spec, output=None, *, backend='standard'):
    if backend not in BACKENDS:
        raise ValueError(f'Unknown backend {backend!r}; expected one of {BACKENDS}')
    shader_tensor = backend == 'shader_tensor'
    spec.validate()
    mantissa_backend=mantissa_setting()
    fusion='hybrid' if shader_tensor else fusion_mode()
    resident_optimized='1' if flag('RT_OPTIMIZE') else '0'
    shader_fp16='1' if flag('RT_SHADER_FP16') else '0'
    tree=environment('RT_TREE')
    if shader_tensor and (mantissa_backend != 'shader' or shader_fp16 != '0' or resident_optimized != '1' or tree != 'direct'):
        raise ValueError('The shader_tensor backend requires --mantissa shader --no-shader-fp16 --optimize --rt-tree direct')
    if tree not in RT_TREE_MODES:
        raise ValueError(f'RT_TREE must be one of {RT_TREE_MODES}')
    if tree in ('cached', 'geometric') and (mantissa_backend != 'rt' or fusion != 'ray' or shader_fp16 != '0' or resident_optimized != '1'):
        raise ValueError(f'The {tree} tree requires --mantissa rt --rt-fusion ray --no-shader-fp16 --optimize')
    operators = rt_operators()
    if operators and (backend != 'rt_function' or fusion != 'ray' or resident_optimized != '1' or ('qk' in operators and mantissa_backend != 'rt')):
        raise ValueError('--rt-ops requires --backend rt_function --rt-fusion ray --optimize and qk requires --mantissa rt')
    model_config=''.join(f'#define {name} {value}\n' for name,value in spec.defines().items())
    model_config += f'#define RT_RESIDENT_OPTIMIZED {resident_optimized}\n'
    model_config += f'#define RT_FUSION {FUSION_MODES.index(fusion)}\n'
    # Hybrid RT uses centered static-grid hits for pairs of input coordinates,
    # then shares the multiples across all consuming channels. Off and ray
    # retain the full weighted pair tree when FP16 is disabled.
    pair_planes = mantissa_backend == 'rt' and shader_fp16 == '0' and fusion != 'hybrid'
    inline_input = resident_optimized == '1' and mantissa_backend == 'shader' and shader_fp16 == '0'
    model_config += f'#define RT_NVFP4_INLINE_INPUT {int(inline_input)}\n'
    model_config += f'#define RT_NVFP4_PLANES {int(pair_planes)}\n'
    model_config += f'#define RT_CACHED_TREE {int(tree != "direct")}\n'
    model_config += f'#define RT_GEOMETRIC_TREE {int(tree == "geometric")}\n'
    model_config += f'#define RT_SHADER_TENSOR {int(shader_tensor)}\n'
    for name in RT_OPERATORS:
        model_config += f'#define RT_OP_{name.upper()} {int(name in operators)}\n'
    model_config += f'#define RT_OP_MASK {sum(1 << RT_OPERATORS.index(op) for op in operators)}\n'
    files=sorted(p for p in NATIVE.rglob('*') if p.is_file())
    digest=hashlib.sha256(spec.fingerprint.encode())
    digest.update(model_config.encode())
    digest.update(mantissa_backend.encode())
    digest.update(resident_optimized.encode())
    digest.update(shader_fp16.encode())
    for p in files: digest.update(p.relative_to(NATIVE).as_posix().encode());digest.update(p.read_bytes())
    shader_compiler=os.environ.get('RT_GLSLANG') or local_tool('glslangValidator')
    validator=os.environ.get('RT_SPIRV_VAL') or local_tool('spirv-val')
    for tool in (shader_compiler,validator,os.environ.get('CXX','g++')):
        if not shutil.which(tool): raise RuntimeError(f'Build tool {tool} is required; install the Vulkan SDK and a C++17 compiler')
    version=subprocess.run([shader_compiler,'--version'],capture_output=True,text=True)
    if version.returncode:raise RuntimeError(version.stderr or version.stdout)
    validator_version=subprocess.run([validator,'--version'],capture_output=True,text=True)
    if validator_version.returncode:raise RuntimeError(validator_version.stderr or validator_version.stdout)
    match=re.search(r'Glslang Version: \d+:(\d+)\.(\d+)',version.stdout)
    vector_decode=bool(match and tuple(map(int,match.groups()))>=(16,6))
    digest.update(str(vector_decode).encode())
    digest.update(Path(__file__).read_bytes())
    build_key=digest.hexdigest()
    target=Path(output) if output else cache_root()/build_key[:20]
    executable=target/('rt_optical_resident.exe' if os.name=='nt' else 'rt_optical_resident')
    marker=target/'complete'
    if executable.exists() and marker.is_file() and marker.read_text(encoding='utf8')==build_key: return executable
    target.mkdir(parents=True,exist_ok=True)
    marker.unlink(missing_ok=True)
    (target/'rt_model_config.h').write_text(model_config,encoding='utf8')
    full=list(spec.full_layers)
    mapping=[full.index(i) if i in full else 0 for i in range(spec.depth)]
    cpp='constexpr uint32_t MODEL_FULL_LAYERS[]={'+','.join(map(str,full or [0]))+'};\n'
    cpp+='constexpr uint32_t MODEL_FULL_INDEX[]={'+','.join(map(str,mapping))+'};\n'
    (target/'rt_layer_map.hpp').write_text(cpp,encoding='utf8')
    commands=[]
    shader_names=('resident_math','resident_mlp','resident_batch2','resident_pack','resident_attention','resident_attention_receipt','resident_attention_dense','resident_attention_local','resident_attention_classes','resident_auxiliary','resident_state','resident_ray','reply_cache','optical_path_key','history_cache','resident_rt_function_arithmetic','resident_rt_function_model','resident_rt_function_nvfp4')
    if spec.full_layers:
        shader_names+=('resident_rt_function_key_index',)
    if spec.recurrent_layers and resident_optimized == '1':
        shader_names+=('resident_math_nvfp4_control',)
    prefill_scratch_names=('resident_attention_prefill_decode','resident_attention_prefill_scratch') if spec.full_layers and spec.attention_head_dim>=64 else ()
    shader_names+=prefill_scratch_names
    local_split_names=()
    if spec.full_layers and 0<spec.attention_head_dim<=256:
        shader_names+=('resident_detector_ordered_scores',
                       'resident_detector_ordered_normalize','resident_detector_ordered_value')
    if spec.full_layers and spec.attention_head_dim==256 and spec.query_width==4*spec.kv_width:
        local_split_names=('resident_attention_local_key','resident_attention_local_value',
                           'resident_attention_local_trace','resident_attention_local_key_fallback',
                           'resident_attention_local_normalize','resident_attention_local_value_chunks',
                           'resident_attention_local_value_merge',
                           'resident_attention_local_block_max','resident_attention_local_block_weights',
                           'resident_attention_local_reference')
        shader_names+=local_split_names
    if not pair_planes:
        shader_names+=tuple('resident_rt_function_nvfp4_batch'+str(tile) for tile in (2,4,8))
    if shader_tensor:
        shader_names+=('resident_nvfp4_cm2','resident_shader_tensor_pack')
    for name in shader_names:
        target_env='vulkan1.3' if name in ('resident_batch2','resident_nvfp4_cm2','resident_attention','resident_auxiliary') or name in prefill_scratch_names else 'vulkan1.2'
        defines=["-DRT_MANTISSA_SHADER="+str(int(mantissa_backend == "shader")),
                 "-DRT_FP16="+shader_fp16]
        if name.startswith('resident_rt_function_nvfp4_batch'):
            defines.append('-DRT_NVFP4_TOKEN_BATCH='+name.rsplit('batch',1)[1])
        source='resident_rt_function_nvfp4.comp' if name.startswith('resident_rt_function_nvfp4_batch') else 'resident_attention_direct.comp' if name=='resident_attention_local' else name+'.comp'
        if name == 'resident_shader_tensor_pack':
            source='resident_pack.comp'
            defines.append('-DRT_SHADER_TENSOR_PACK=1')
        if name == 'resident_math_nvfp4_control':
            source='resident_math.comp'
            defines.append('-DRT_NVFP4_CONTROL=1')
        optimization=['-Os'] if name in local_split_names or name=='resident_attention_prefill_decode' else []
        commands += [[shader_compiler,'-V',*optimization,'--target-env',target_env,'-DRT_VECTOR_DECODE='+str(int(vector_decode)),'-I'+str(target),'-I'+str(NATIVE/'shaders'),*defines,str(NATIVE/'shaders'/source),'-o',str(target/(name+'.spv'))],
                     [validator,'--target-env',target_env,str(target/(name+'.spv'))]]
        if name=='resident_attention_receipt':
            # Compile the TC variant from the same source; keep the portable
            # FP32 module free of cooperative-matrix capability requirements.
            commands += [[shader_compiler,'-V','--target-env','vulkan1.3','-DRT_ATTENTION_TC=1','-I'+str(target),'-I'+str(NATIVE/'shaders'),str(NATIVE/'shaders'/source),'-o',str(target/(name+'_tc.spv'))],
                         [validator,'--target-env','vulkan1.3',str(target/(name+'_tc.spv'))]]
    flags=['-static-libgcc','-static-libstdc++','-Wl,-Bstatic,--whole-archive','-lwinpthread','-Wl,--no-whole-archive,-Bdynamic','-lvulkan-1'] if os.name=='nt' else ['-lvulkan','-pthread']
    commands += [[os.environ.get('CXX','g++'),'-std=c++17','-O3','-ffp-contract=off','-I'+str(target),'-I'+str(NATIVE/'include'),str(NATIVE/'src/optical_resident.cpp'),*flags,'-o',str(executable)]]
    options={'creationflags':subprocess.CREATE_NO_WINDOW} if os.name=='nt' else {}
    shader_cache=cache_root()/'shader-cache'
    include_pattern=re.compile(r'^\s*#\s*include\s+["<]([^">]+)[">]')
    pending_cache={}
    def include_closure(source):
        pending=[Path(source).resolve()]
        found=set()
        while pending:
            current=pending.pop()
            if current in found or not current.is_file():
                continue
            found.add(current)
            try: lines=current.read_text(encoding='utf8').splitlines()
            except UnicodeDecodeError: continue
            for line in lines:
                match=include_pattern.match(line)
                if not match: continue
                reference=match.group(1)
                candidates=(current.parent/reference,NATIVE/'shaders'/reference,target/reference,NATIVE/'src'/reference)
                resolved=next((candidate.resolve() for candidate in candidates if candidate.is_file()),None)
                if resolved is not None: pending.append(resolved)
        return sorted(found,key=lambda value:value.as_posix())
    cache_hits=0
    for command in commands:
        if command[0]==shader_compiler:
            output_index=command.index('-o')+1
            output_path=Path(command[output_index])
            source_path=Path(command[output_index-2])
            normalized=[]
            for argument in command:
                if argument=='-I'+str(target): normalized.append('-I<generated>')
                elif argument==str(output_path): normalized.append('<output>')
                else: normalized.append(argument)
            cache_digest=hashlib.sha256()
            cache_digest.update(json.dumps(normalized,separators=(',',':')).encode())
            cache_digest.update(version.stdout.encode());cache_digest.update(validator_version.stdout.encode())
            for dependency in include_closure(source_path):
                try: identity=dependency.relative_to(NATIVE).as_posix()
                except ValueError: identity='<generated>/'+dependency.name
                cache_digest.update(identity.encode());cache_digest.update(dependency.read_bytes())
            cache_path=shader_cache/(cache_digest.hexdigest()+'.spv')
            if cache_path.is_file():
                output_path.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(cache_path,output_path)
                cache_hits+=1
            else:
                r=subprocess.run(command,capture_output=True,text=True,encoding='utf8',errors='replace',**options)
                if r.returncode:raise RuntimeError(r.stdout+r.stderr)
                pending_cache[str(output_path)]=cache_path
            continue
        r=subprocess.run(command,capture_output=True,text=True,encoding='utf8',errors='replace',**options)
        if r.returncode: raise RuntimeError(r.stdout+r.stderr)
        cache_path=pending_cache.pop(command[-1],None) if command[0]==validator else None
        if cache_path:
            shader_cache.mkdir(parents=True,exist_ok=True)
            temporary=cache_path.with_suffix(f'.{os.getpid()}.partial')
            shutil.copyfile(command[-1],temporary)
            temporary.replace(cache_path)
    (target/'shader-cache-hits').write_text(str(cache_hits),encoding='ascii')
    marker.write_text(build_key,encoding='utf8')
    return executable

def add_features(parser):
    add_rt_operators(parser)
    parser.add_argument('--backend', choices=BACKENDS, default='standard',
                        help='resident backend; shader_tensor uses the llama.cpp Vulkan cooperative matrix port')
    parser.add_argument('--rt-fusion', choices=FUSION_MODES, default=None,
                        help='Fuse gates and attention. With rt mantissas and FP16 off, ray uses a paired '
                             'intersection tree and hybrid uses a shared RT product table with shader sums. '
                             'Both modes may change output tokens.')
    parser.add_argument('--mantissa', choices=('shader','rt'), default=None,
                        help='mantissa arithmetic: shader (default) or rt triangle intersections')
    parser.add_argument('--rt-tree', choices=RT_TREE_MODES, default=None,
                        help='Choose direct intersections, cached integer leaves, or geometric leaf lookup and RT sums. '
                             'Both cache modes require optimized rt + ray with shader FP16 off and can change output tokens.')
    parser.add_argument('--shader-fp16', action=argparse.BooleanOptionalAction, default=None,
                        help='compute NVFP4 group dots in shader FP16 (requires shaderFloat16)')
    parser.add_argument('--optimize', action=argparse.BooleanOptionalAction, default=None,
                        help='resident optimized path, default on; --no-optimize restores history BLAS and eager vocabulary')

def main(argv=None):
    p=argparse.ArgumentParser(prog='rt-build',description=__doc__)
    p.add_argument('model',type=Path,nargs='?',help='Asset directory (required unless --clean is given)')
    p.add_argument('--output',type=Path)
    p.add_argument('--clean',action='store_true',
                   help='Remove cached workers and SPIR-V modules under RT_HOME/build, keep the newest builds, and exit')
    p.add_argument('--keep',type=int,default=None,metavar='N',
                   help='With --clean, keep the N newest complete builds and the SPIR-V modules they reference (default 0)')
    add_features(p)
    args=p.parse_args(argv)
    if args.clean:
        if args.model is not None or args.output is not None:
            p.error('--clean cannot be combined with a model or --output')
        keep=0 if args.keep is None else args.keep
        if keep<0:p.error('--keep must be zero or positive')
        print(json.dumps({'cache':str(cache_root()),**clean_cache(keep)},ensure_ascii=False))
        return
    if args.keep is not None:p.error('--keep requires --clean')
    if args.model is None:p.error('the following arguments are required: model')
    if args.backend == 'shader_tensor' and args.rt_fusion is not None:
        p.error('--backend shader_tensor does not use --rt-fusion')
    configure_environment(mantissa=args.mantissa,rt_fusion=args.rt_fusion,rt_tree=args.rt_tree,rt_ops=args.rt_ops,
                          shader_fp16=args.shader_fp16,optimize=args.optimize)
    print(build(asset_spec(args.model),args.output,backend=args.backend))

if __name__=='__main__':main()
