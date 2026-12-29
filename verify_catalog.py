"""Arithmetic audit only. No observational data or fitting."""
from fractions import Fraction as F
from decimal import Decimal
from math import degrees, asin, sqrt
from pathlib import Path
lines = Path(__file__).with_name("relations.tsv").read_text(encoding="utf-8").splitlines()[1:]
values = [128+9+F(27,750), F(23870,13), F(727,726), 207-F(6,26),
          27*128+21+F(6,26), F(2,3), F(2,9), F(17,144), F(3,13),
          267-5+F(5,12), F(11,8), F(9,40), F(4,13), F(6,11), F(3,136),
          F("6.4")/27**7, F(3)**-256, tuple(F(x,267) for x in (13,72,182)),
          F(1820,27), F(1820,27)*F(13,12), F(247,256), (4**3,20),
          F(119,135), F(25,24), F(113,114), F(27,9)]
if len(lines)!=26 or sum(values[17])!=1:
    raise ValueError("catalog size or normalization")
print("| # | Quantity | Expression | Value |")
print("|---|---|---|---|")
for i,(line,val) in enumerate(zip(lines,values,strict=True),1):
    label,expr,expected=line.split("\t")
    xs=val if isinstance(val,tuple) else (val,)
    if tuple(map(F,expected.split(",")))!=xs:
        raise ValueError(label)
    print(f"| {i} | {label} | {expr} | "+", ".join(
        format(Decimal(x.numerator)/x.denominator,".10g") for x in xs)+" |")
print("\nθ₂₃ (first quadrant) for 6/11 =",degrees(asin(sqrt(values[13]))),"degrees.")
