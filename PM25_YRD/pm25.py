"""长三角 PM2.5 年归因死亡，Python 3.8+，无需安装第三方包。
python pm25.py grids.csv > result.csv
python pm25.py grids.csv --c0 5 > sensitivity.csv
输入 UTF-8 CSV，每格一行，列名 grid_id,province,pop20plus,pm25_h,pm25_d
省份用沪苏浙皖的全称或 31/32/33/34。人口为格内≥20岁人数，浓度为年均 µg/m³。
H 为小时反演合成日均后求年均，D 为直接日均反演后求年均。可只提供一列浓度。
参数取自 EV 正文 §2.6 和补充表 S5。这里计算基线负担，C0=0 仅为复现对照。
"""
import argparse
import csv
import math
import sys

RATE = 849.87 / 100000  # GBD 2016，项目统一全因年死亡率
RR = (1.017, 1.064, 1.115)  # Burnett et al. 2018, Table S1, China，按论文取值
NAMES = {"31":"上海", "32":"江苏", "33":"浙江", "34":"安徽"}


def valid(x):
    x = float(x)
    if not math.isfinite(x) or x < 0:
        raise ValueError("人口、浓度和阈值必须是非负有限数，请检查缺测值")
    return x


def deaths(pop20plus, annual_pm25, c0=0.0, rr10=1.064):
    """单格年度归因死亡，保留小数。基线死亡数取当前暴露下的全因死亡数。"""
    excess = max(valid(annual_pm25) - valid(c0), 0.0)
    beta = math.log(rr10) / 10.0
    return valid(pop20plus) * RATE * (-math.expm1(-beta * excess))


def rows(data, c0=0.0):
    totals = {}
    seen = set()
    for i, row in enumerate(data, 2):
        try:
            key = row["grid_id"].strip()
            if not key or key in seen:
                raise ValueError("格号为空或重复")
            seen.add(key)
            name = row["province"].strip().rstrip("省市")
            name = NAMES.get(name, name)
            if name not in NAMES.values():
                raise ValueError("省份不在沪苏浙皖内")
            pop = valid(row["pop20plus"])
            fields = [k for k in ("pm25_h", "pm25_d") if k in row]
            if not fields:
                raise ValueError("至少需要一列 pm25_h 或 pm25_d")
            for k in fields:
                c = valid(row[k])
                v = [int(pop > 0), pop, pop*c, *(deaths(pop,c,c0,r) for r in RR)]
                for region in (name, "合计"):
                    acc = totals.setdefault((k,region), [0]*6)
                    for j, x in enumerate(v):
                        acc[j] += x
        except (AttributeError, ValueError, TypeError, KeyError) as e:
            raise ValueError(f"输入第 {i} 行有误：{e}") from e
    if not seen:
        raise ValueError("输入为空")
    for k in fields:
        for area in [*NAMES.values(), "合计"]:
            if (k,area) not in totals:
                raise ValueError(f"缺少{area}数据，请核对行政区范围")
            n,p,pc,lo,mid,hi = totals[k,area]
            if p <= 0:
                raise ValueError(f"{area}没有成年人口")
            yield [k,area,c0,n,p,pc/p,lo,mid,hi]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file")
    parser.add_argument("--c0", type=valid, default=0.0)
    args = parser.parse_args()
    with open(args.csv_file, encoding="utf-8-sig", newline="") as f:
        result = list(rows(csv.DictReader(f), args.c0))
    out = csv.writer(sys.stdout)
    out.writerow("field,region,c0,populated_cells,pop20plus,pop_weighted_pm25,deaths_rr1017,deaths_rr1064,deaths_rr1115".split(","))
    out.writerows(result)
