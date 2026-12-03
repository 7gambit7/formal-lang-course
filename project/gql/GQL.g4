/*
 * Graph query language (task 11).
 * Parser rule names follow the concrete syntax from tasks.md.
 */
grammar GQL;

// ---------------------------------------------------------------- parser

prog    : stmt* EOF ;

stmt    : bind
        | add
        | remove
        | declare
        ;

declare : LET VAR IS GRAPH ;
bind    : LET VAR ASSIGN expr ;
remove  : REMOVE (VERTEX | EDGE | VERTICES) expr FROM VAR ;
add     : ADD (VERTEX | EDGE) expr TO VAR ;

expr    : NUM
        | CHAR
        | VAR
        | edge_expr
        | set_expr
        | regexp
        | select
        ;

set_expr  : LBRACKET expr (COMMA expr)* RBRACKET ;
edge_expr : LPAREN expr COMMA expr COMMA expr RPAREN ;

// Higher alternatives bind tighter: ^ > . > & > |
regexp  : CHAR
        | VAR
        | LPAREN regexp RPAREN
        | regexp CARET range_
        | regexp DOT regexp
        | regexp AMP regexp
        | regexp BAR regexp
        ;

range_  : LBRACKET NUM DOTDOT NUM? RBRACKET ;

select  : v_filter? v_filter?
          RETURN VAR (COMMA VAR)?
          WHERE VAR REACHABLE FROM VAR IN VAR BY expr
        ;

v_filter : FOR VAR IN expr ;

// ----------------------------------------------------------------- lexer

LET       : 'let' ;
IS        : 'is' ;
GRAPH     : 'graph' ;
REMOVE    : 'remove' ;
ADD       : 'add' ;
VERTEX    : 'vertex' ;
VERTICES  : 'vertices' ;
EDGE      : 'edge' ;
FROM      : 'from' ;
TO        : 'to' ;
FOR       : 'for' ;
IN        : 'in' ;
RETURN    : 'return' ;
WHERE     : 'where' ;
REACHABLE : 'reachable' ;
BY        : 'by' ;

ASSIGN    : '=' ;
COMMA     : ',' ;
LPAREN    : '(' ;
RPAREN    : ')' ;
LBRACKET  : '[' ;
RBRACKET  : ']' ;
DOTDOT    : '..' ;
DOT       : '.' ;
CARET     : '^' ;
AMP       : '&' ;
BAR       : '|' ;

NUM       : '0' | [1-9] DIGIT* ;
VAR       : LOWER (LOWER | DIGIT)* ;
CHAR      : '"' LOWER '"' ;

fragment LOWER : [a-z] ;
fragment DIGIT : [0-9] ;

SPACE     : [ \t\r\n]+ -> channel(HIDDEN) ;
