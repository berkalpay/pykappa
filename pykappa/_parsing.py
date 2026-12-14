"""For parsing the Kappa language into PyKappa objects."""

from lark import Lark, Tree, Token, Transformer

from pykappa.pattern import Site, Agent, Pattern, _CounterOperation, _TypedPartner
from pykappa.rule import Rule
from pykappa.expression import Expression

kappa_parser = Lark.open(
    "kappa.lark", rel_to=__file__, start="kappa_input", maybe_placeholders=False
)


class KappaTransformer(Transformer):
    """Transforms Lark parse trees into Kappa objects (Site, Agent, Pattern, Rule)."""

    # --- Site transformations ---
    def site_name(self, children):
        return str(children[0])

    def agent_name(self, children):
        return str(children[0])

    def state(self, children):
        match children:
            case [Token("COUNTER_OPERATOR", op), Token("SITE_INT", value)]:
                return ("state", _CounterOperation(str(op), int(value)))
            case [Token("SITE_INT", value)]:
                return ("state", int(value))
            case [str(state)]:
                return ("state", str(state))
            case [Tree(data="unspecified")]:
                return ("state", "?")
            case _:
                raise ValueError(f"Unexpected internal state: {children[0]}")

    def partner(self, children):
        match children:
            case ["#"]:
                return ("partner", "#")
            case ["_"]:
                return ("partner", "_")
            case ["."]:
                return ("partner", ".")
            case [Token("INT", x)]:
                return ("partner", int(x))
            case [site_name, agent_name]:
                return ("partner", _TypedPartner(str(site_name), str(agent_name)))
            case [Tree(data="unspecified")]:
                return ("partner", "?")
            case _:
                raise ValueError(f"Unexpected link state: {children}")

    def site(self, children):
        # children[0] is site_name
        # children[1] and children[2] are tuples: ("state"|"partner", value)
        site_name = children[0]
        state = "?"
        partner = "?"

        for child in children[1:]:
            if isinstance(child, tuple):
                tag, value = child
                if tag == "state":
                    state = value
                elif tag == "partner":
                    partner = value

        return Site(label=site_name, state=state, partner=partner)

    def undetermined(self, children):
        return Tree("unspecified", [])

    # --- Agent transformations ---
    def interface(self, children):
        return children  # List of sites

    def agent(self, children):
        # First child is agent_name, second is interface (list of sites)
        agent_type = children[0]
        sites = children[1] if len(children) > 1 else []

        return Agent(type=agent_type, sites=sites)

    # --- Pattern transformations ---
    def pattern(self, children):
        agents = [c for c in children if isinstance(c, Agent)]
        return Pattern(agents=agents)

    # --- Rule transformations ---
    def label(self, children):
        return children[0].value.strip("'\"")

    def rate(self, children):
        # Transform the algebraic_expression tree into an Expression
        expr_tree = children[0]
        return ExpressionTransformer().transform(expr_tree)

    def rule_expression(self, children):
        mid_idx = next(i for i, child in enumerate(children) if child in ("->", "<->"))

        def agents(items):
            return [
                None if child == "." else child
                for child in items
                if child == "." or isinstance(child, Agent)
            ]

        left_agents = agents(children[:mid_idx])
        right_agents = agents(children[mid_idx + 1 :])
        return (Pattern(left_agents), Pattern(right_agents))

    def rev_rule_expression(self, children):
        return self.rule_expression(children)

    def declared_token_name(self, children):
        return str(children[0])

    def declared_token(self, children):
        return ("declare_token", str(children[0]))

    def token_update(self, children):
        expr = ExpressionTransformer().transform(children[0])
        return (expr, children[1])

    def token(self, children):
        return children

    def _extract_rule_parts(self, children):
        patterns = None
        rates = []
        token_updates = []
        for child in children:
            if (
                isinstance(child, tuple)
                and len(child) == 2
                and isinstance(child[0], Pattern)
            ):
                patterns = child
            elif (
                isinstance(child, list)
                and child
                and isinstance(child[0], tuple)
                and isinstance(child[0][0], Expression)
            ):
                token_updates = child
            elif isinstance(child, Expression):
                rates.append(child)
        return patterns, rates, token_updates

    def f_rule(self, children):
        patterns, rates, token_updates = self._extract_rule_parts(children)
        left, right = patterns
        return [Rule(left, right, rates[0], "any", token_updates)]

    def fr_rule(self, children):
        patterns, rates, token_updates = self._extract_rule_parts(children)
        left, right = patterns
        return [
            Rule(left, right, rates[0], "any", token_updates),
            Rule(right, left, rates[1], "any", token_updates),
        ]

    def ambi_rule(self, children):
        patterns, rates, token_updates = self._extract_rule_parts(children)
        left, right = patterns
        rules = []
        try:
            if rates[0].evaluate() != 0:
                rules.append(Rule(left, right, rates[0], "different", token_updates))
        except:
            rules.append(Rule(left, right, rates[0], "different", token_updates))
        try:
            if rates[1].evaluate() != 0:
                rules.append(Rule(left, right, rates[1], "same", token_updates))
        except:
            rules.append(Rule(left, right, rates[1], "same", token_updates))
        return rules

    def ambi_fr_rule(self, children):
        patterns, rates, token_updates = self._extract_rule_parts(children)
        left, right = patterns
        rules = self.ambi_rule(children)
        rules.append(Rule(right, left, rates[2], "any", token_updates))
        return rules


class ExpressionTransformer(Transformer):
    """Transforms a Lark ParseTree into an Expression object."""

    @classmethod
    def from_tree(cls, tree: Tree) -> Expression:
        return cls().transform(tree)

    def algebraic_expression(self, children):
        if len(children) == 1:
            return children[0]
        if len(children) == 3 and children[0] == "(" and children[2] == ")":
            return children[1]
        raise Exception(f"Invalid algebraic expression: {children}")

    # --- Literals ---
    def SIGNED_FLOAT(self, token):
        return Expression("literal", value=float(token.value))

    def SIGNED_INT(self, token):
        return Expression("literal", value=int(token.value))

    # --- Variables/Constants ---
    def declared_variable_name(self, children):
        return Expression("variable", name=children[0].value.strip("'\""))

    def declared_token_name(self, children):
        return str(children[0])

    def reserved_variable_name(self, children):
        child = children[0]
        if isinstance(child, str):
            return Expression("token_value", name=child)
        return Expression("reserved_variable", value=child)

    def pattern(self, children):
        # Use KappaTransformer for pattern parsing
        pattern = KappaTransformer().transform(Tree("pattern", children))
        assert (
            len(pattern.components) == 1
        ), f"The pattern {pattern} must consist of a single component."
        component = pattern.components[0]
        return Expression(
            "component_pattern",
            value=component,
            n_symmetries=len(list(component.isomorphisms(component))),
        )

    def defined_constant(self, children):
        return Expression("defined_constant", name=children[0].value)

    # --- Operations ---
    def binary_op_expression(self, children):
        left, op, right = children
        return Expression("binary_op", operator=op, left=left, right=right)

    def binary_op(self, children):
        return children[0]

    def unary_op_expression(self, children):
        op, child = children
        return Expression("unary_op", operator=op, child=child)

    def unary_op(self, children):
        return children[0]

    def list_op(self, children):
        return children[0].value

    def list_op_expression(self, children):
        op, *args = children
        return Expression("list_op", operator=op, children=args)

    # --- Ternary Conditional ---
    def conditional_expression(self, children):
        cond, true_expr, false_expr = children
        return Expression(
            "conditional", condition=cond, true_expr=true_expr, false_expr=false_expr
        )

    # --- Boolean Logic ---
    def boolean_expression(self, children):
        if len(children) == 3:
            left, op, right = children
            return Expression("comparison", operator=op.value, left=left, right=right)
        # Handle other boolean cases
        return children[0]

    def TRUE(self, token):
        return Expression("boolean_literal", value=True)

    def FALSE(self, token):
        return Expression("boolean_literal", value=False)
