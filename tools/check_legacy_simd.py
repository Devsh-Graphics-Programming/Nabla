#!/usr/bin/env python3
"""Find references to Nabla's retired SIMD types and deprecated core math.

Scan the working tree (including non-ignored new files) or a Git revision.
Scan submodules separately with --repo. Skip 3rdparty, comments and strings.
Math checks look for explicit core:: names, including nbl::core:: and templates.
Only literal #if 0/1 branches are evaluated. Count each matching line once.
Build options, include reachability and macro expansion are not evaluated.
Exit with 1 for matches, 0 for none, or 2 if the scan failed.
"""

import argparse
import re
import subprocess
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXTENSIONS = {
    ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".inl", ".inc",
    ".tcc", ".ipp", ".cu", ".cuh", ".hlsl", ".glsl", ".in",
}

# Exact identifiers keep hardware flags and names like getAsVectorSIMDf out of the results.
VECTOR = re.compile(
    r"\b(?:vectorSIMD(?:f|Bool|IntBase|_[0-9]+|[iu][0-9]+)?"
    r"|vector[0-9]+d(?:f|b|[iu][0-9]+)_SIMD|constructVecorSIMDFromHLSLVector)\b"
)
RELATED = re.compile(
    r"\b(?:matrix(?:3x4|4)SIMD|plane3dSIMDf|core\s*::\s*quaternion"
    r"|SIMD_(?:8|16|32)bitSwizzleAble)\b"
)
HEADER = re.compile(
    r'^\s*#\s*include\s*[<"](?:[^>"]*[/\\])?'
    r'(?:matrix(?:3x4|4)SIMD(?:_impl)?|plane3dSIMD|SIMDswizzle|quaternion)\.h[>"]'
)

# Keep the names here so the same checks work on old revisions and submodules.
# core/definitions.h marks glslFunctions and floatutil as deprecated. floatutil.h
# explicitly keeps nan, infinity, isnan and isinf for builds with fast math.
CORE_MATH_NAMES = (
    # glslFunctions.h
    "radians degrees sin cos sqrt inversesqrt reciprocal reciprocal_approxim exp2 "
    "fma mix abs sign floor trunc round roundEven ceil fract mod modf min max clamp lerp "
    "dot lengthsquared length distance distancesquared cross normalize transpose "
    "bitfieldExtract bitfieldInsert equals iszero intBitsToFloat uintBitsToFloat "
    "floatBitsToInt floatBitsToUint gcd sinc d_sinc cyl_bessel_i d_cyl_bessel_i "
    "KaiserWindow d_KaiserWindow "
    # floatutil.h
    "ROUNDING_ERROR PI RECIPROCAL_PI HALF_PI IR FR equalsByUlp "
    "unpack11bitFloat to11bitFloat unpack10bitFloat to10bitFloat "
    # Explicitly deprecated wrappers in intutil.h
    "isNPoT isPoT roundUpToPoT roundDownToPoT roundUp align createBitmask"
).split()
MATH_ALTERNATIVES = "|".join(CORE_MATH_NAMES)
CORE_MATH = re.compile(r"\bcore\s*::\s*(?:" + MATH_ALTERNATIVES + r")\b")

# Preserve include operands and line numbers while masking comments and literals.
TOKEN = re.compile(
    r'(?P<include>^[ \t]*#[ \t]*include[ \t]*[<"][^>"\n]*[>"])'
    r'|//[^\n]*|/\*.*?(?:\*/|\Z)'
    r'|R"(?P<delimiter>[^ ()\\\s]{0,16})\(.*?\)(?P=delimiter)"'
    r"""|"(?:\\.|[^"\\\n])*"|(?<!\w)'(?:\\.|[^'\\\n])*'""",
    re.MULTILINE | re.DOTALL,
)
DIRECTIVE = re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)")


def references(source, mode="all"):
    def mask(match):
        return match["include"] or " " + "\n" * match[0].count("\n")

    disabled = False
    stack = []
    original = source.split("\n")
    for number, line in enumerate(TOKEN.sub(mask, source).split("\n"), 1):
        directive = DIRECTIVE.match(line)
        if directive:
            kind, expr = directive.groups()
            expr = expr.strip()
            if expr in ("(0)", "(1)"):
                expr = expr[1]
            if kind in ("if", "ifdef", "ifndef"):
                stack.append((disabled, kind == "if" and expr == "1"))
                disabled = disabled or (kind == "if" and expr == "0")
            elif kind == "endif" and stack:
                disabled, _ = stack.pop()
            elif kind in ("elif", "else") and stack:
                parent, taken = stack[-1]
                disabled = parent or taken or expr == "0"
                stack[-1] = (parent, taken or expr == "1")

        categories = []
        if mode != "math" and VECTOR.search(line):
            categories.append("SIMD")
        elif mode in ("all", "simd") and (HEADER.match(line) or RELATED.search(line)):
            categories.append("SIMD")
        if mode in ("all", "math") and CORE_MATH.search(line):
            categories.append("core math")
        if categories:
            yield number, disabled, original[number - 1].strip(), categories


def sources(repo, revision, paths, mode="all"):
    # Ask Git for candidate files only, then read complete files for lexical context.
    git = ["git", "-C", str(repo)]
    args = ["grep", "-Ilz", "-E"]
    if mode != "math":
        args.extend(["-e", "SIMD|quaternion"])
    if mode in ("all", "math"):
        # Avoid loading every file using core:: utilities. A block comment
        # can separate tokens, so leave those cases to the masked scan.
        args.extend(["-e", r"core[[:space:]]*(/\*|::[[:space:]]*(/\*|" + MATH_ALTERNATIVES + "))"])
    if revision:
        tree = subprocess.check_output(
            git + ["rev-parse", "--verify", "--end-of-options", revision + "^{tree}"]
        ).decode().strip()
        args.append(tree)
    else:
        args.append("--untracked")
    result = subprocess.run(git + args + ["--", *paths, ":(exclude)3rdparty"], stdout=subprocess.PIPE)
    if result.returncode == 1:
        return
    result.check_returncode()
    for name in result.stdout.decode().split("\0"):
        path = name.partition(":")[2] if revision else name
        if Path(path).suffix.lower() not in EXTENSIONS:
            continue
        data = subprocess.check_output(git + ["show", name]) if revision else (repo / path).read_bytes()
        yield path, data.decode("utf-8", errors="replace").replace("\r\n", "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="Git paths relative to the repository root")
    parser.add_argument("--repo", type=Path, default=ROOT, help="repository to scan (default: Nabla)")
    parser.add_argument("--rev", help="scan a commit instead of the working tree")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--math-only", dest="mode", action="store_const", const="math",
                       help="limit to deprecated core:: math functions")
    modes.add_argument("--simd-only", dest="mode", action="store_const", const="simd",
                       help="limit to legacy SIMD types and headers")
    modes.add_argument("--vectors-only", dest="mode", action="store_const", const="vectors",
                       help="limit to retired vector names")
    parser.set_defaults(mode="all")
    parser.add_argument("--include-disabled", action="store_true", help="also report disabled branches")
    parser.add_argument("--summary", action="store_true", help="print counts per file")
    args = parser.parse_args()
    lines = files = disabled_lines = 0
    totals = Counter()
    try:
        for path, source in sources(args.repo, args.rev, args.paths, args.mode):
            count = 0
            for number, disabled, code, categories in references(source, args.mode):
                if disabled:
                    disabled_lines += 1
                    if not args.include_disabled:
                        continue
                count += 1
                totals.update(categories)
                if not args.summary:
                    label = "[disabled] " if disabled else ""
                    if args.mode == "all":
                        label += f"[{', '.join(categories)}] "
                    print(f"{path}:{number}: {label}{code}")
            if count:
                files += 1
                lines += count
                if args.summary:
                    print(f"{path}: {count}")
    except (OSError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    action = "included" if args.include_disabled else "excluded"
    print(f"{lines} matching lines in {files} files ({disabled_lines} disabled lines {action})")
    if args.mode == "all":
        overlap = totals["SIMD"] + totals["core math"] - lines
        print(f"{totals['SIMD']} SIMD lines, {totals['core math']} core math lines ({overlap} in both)")
    return int(lines != 0)


if __name__ == "__main__":
    raise SystemExit(main())
