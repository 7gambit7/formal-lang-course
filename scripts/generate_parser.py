"""Build Python sources of the query language parser from project/gql/GQL.g4.

Usage: python scripts/generate_parser.py

The ANTLR jar is obtained with antlerinator (installed together with
grammarinator), so only `java` must be available. The output directory
project/gql/antlr is git-ignored.
"""

import subprocess

import antlerinator
import shared

ANTLR = "4.13.1"  # must match antlr4-python3-runtime
GQL_DIR = shared.ROOT / "project" / "gql"


def main():
    jar = shared.ROOT / ".antlr" / f"antlr-{ANTLR}.jar"
    antlerinator.download(version=ANTLR, path=str(jar), lazy=True)
    out = GQL_DIR / "antlr"
    # Run from the grammar directory so that files land directly in `out`
    cmd = ["java", "-jar", str(jar), "-Dlanguage=Python3", "-visitor", "-listener"]
    cmd += ["-o", out.name, "GQL.g4"]
    subprocess.run(cmd, cwd=GQL_DIR, check=True)
    (out / "__init__.py").write_text("")
    print(f"Parser generated in {out}")


if __name__ == "__main__":
    main()
