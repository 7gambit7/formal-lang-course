"""Task 11: parser for the graph query language and parse tree traversals."""

from antlr4 import CommonTokenStream, InputStream, ParserRuleContext, ParseTreeWalker
from antlr4.error.ErrorListener import ErrorListener

from project.gql.antlr.GQLLexer import GQLLexer
from project.gql.antlr.GQLListener import GQLListener
from project.gql.antlr.GQLParser import GQLParser
from project.gql.antlr.GQLVisitor import GQLVisitor

# grammarinator serializes the EOF leaf of a tree as this text
_EOF_TEXT = "<EOF>"


class _CollectingErrorListener(ErrorListener):
    """Keeps diagnostics instead of printing them to stderr."""

    def __init__(self):
        super().__init__()
        self.messages: list[str] = []

    def syntaxError(self, recognizer, offendingSymbol, line, column, msg, e):
        self.messages.append(f"{line}:{column}: {msg}")


def _parse(program: str) -> tuple[GQLParser.ProgContext, list[str]]:
    listener = _CollectingErrorListener()

    lexer = GQLLexer(InputStream(program))
    lexer.removeErrorListeners()
    lexer.addErrorListener(listener)

    parser = GQLParser(CommonTokenStream(lexer))
    parser.removeErrorListeners()
    parser.addErrorListener(listener)

    return parser.prog(), listener.messages


def program_to_tree(program: str) -> tuple[ParserRuleContext, bool]:
    tree, problems = _parse(program.replace(_EOF_TEXT, " "))
    return tree, not problems


class _SizeVisitor(GQLVisitor):
    """Each rule node yields 1 + sizes of its children, each leaf yields 1."""

    def defaultResult(self):
        return 1

    def aggregateResult(self, aggregate, nextResult):
        return aggregate + nextResult

    def visitTerminal(self, node):
        return 1

    def visitErrorNode(self, node):
        return 1


def nodes_count(tree: ParserRuleContext) -> int:
    return tree.accept(_SizeVisitor())


class _Printer(GQLListener):
    """Restores program text: tokens separated by spaces, one statement per line."""

    def __init__(self):
        self.lines: list[list[str]] = []

    def enterStmt(self, ctx: GQLParser.StmtContext):
        self.lines.append([])

    def visitTerminal(self, node):
        if node.getSymbol().type == GQLParser.EOF:
            return
        if not self.lines:
            self.lines.append([])
        self.lines[-1].append(node.getText())


def tree_to_program(tree: ParserRuleContext) -> str:
    printer = _Printer()
    ParseTreeWalker.DEFAULT.walk(printer, tree)
    return "\n".join(" ".join(line) for line in printer.lines)
