import pytest

from project.task11 import nodes_count, program_to_tree, tree_to_program

EXAMPLE_FROM_TASK = """
let g is graph

add edge (1, "a", 2) to g
add edge (2, "a", 3) to g
add edge (3, "a", 1) to g
add edge (1, "c", 5) to g
add edge (5, "b", 4) to g
add edge (4, "b", 5) to g

let q = "a"^[1..3] . q . "b"^[2..3] | "c"

let r1 = for v in [2] return u where u reachable from v in g by q

add edge (5, "d", 6) to g

let r2 = for v in [2,3] return u,v where u reachable from v in g by (q . "d")
"""

CORRECT = [
    EXAMPLE_FROM_TASK,
    "let graph1 is graph",
    "add vertex 42 to graph1",
    'remove edge (7, "z", 8) from h',
    "remove vertices [4, 5, 6] from h",
    'let e = (a, "x", [1, 2])',
    'let s = ["a", b, 3]',
    'let w = ((("k")))',
    'let w = "k" ^ [0 .. 0] . "m" ^ [5..]',
    "let w = a & b | c . d",
    "let t = return x where x reachable from y in h by w",
    "let t = for y in t2 for x in [9] return x, y where y reachable from x in h by w",
    "remove vertices return x where x reachable from y in h by w from h",
]

INCORRECT = [
    "let h is",
    "let 1 = h",
    "let h = ",
    "add vertices [1] to h",
    "remove vertex 1",
    'let e = (1, "a")',
    "let s = []",
    'let w = "a" ^ []',
    'let w = "a" ^ [..2]',
    'let w = "a" &',
    "let w = 007",
    "let W = 1",
    'let w = "B"',
    "let is = 1",
    "let r = return x, y, z where x reachable from y in h by w",
    "let r = for x in [1] return x",
    "let h is graph ;",
]


@pytest.mark.parametrize("program", CORRECT)
def test_correct_programs_are_accepted(program):
    assert program_to_tree(program)[1]


@pytest.mark.parametrize("program", INCORRECT)
def test_incorrect_programs_are_rejected(program):
    assert not program_to_tree(program)[1]


@pytest.mark.parametrize("program", CORRECT)
def test_printing_is_stable(program):
    first, _ = program_to_tree(program)
    text = tree_to_program(first)
    second, ok = program_to_tree(text)
    assert ok
    assert nodes_count(second) == nodes_count(first)
    assert tree_to_program(second) == text


def test_one_statement_per_line():
    tree, _ = program_to_tree(EXAMPLE_FROM_TASK)
    lines = tree_to_program(tree).splitlines()
    assert len(lines) == 11
    assert lines[0] == "let g is graph"
    assert lines[-1] == (
        "let r2 = for v in [ 2 , 3 ] return u , v "
        'where u reachable from v in g by ( q . "d" )'
    )


@pytest.mark.parametrize(
    "program, size",
    [
        # prog, EOF
        ("", 2),
        # prog, stmt, add, expr + 'add' 'vertex' NUM 'to' VAR + EOF
        ("add vertex 1 to g", 10),
    ],
)
def test_nodes_count(program, size):
    tree, _ = program_to_tree(program)
    assert nodes_count(tree) == size


def test_eof_text_from_generator_is_ignored():
    tree, ok = program_to_tree("let g is graph <EOF>\n")
    assert ok
    assert tree_to_program(tree) == "let g is graph"


def test_regexp_operators_priority():
    tree, _ = program_to_tree('let w = "a" | "b" & "c" . "d" ^ [1..]')
    node = tree.stmt(0).bind().expr().regexp()
    ops = []
    while node.range_() is None and node.getChildCount() == 3:
        ops.append(node.getChild(1).getText())
        node = node.regexp(1)
    assert ops == ["|", "&", "."]
    assert node.getChild(1).getText() == "^"
    assert node.regexp(0).getText() == '"d"'
