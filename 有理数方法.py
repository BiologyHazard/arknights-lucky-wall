"""
本文件由 AI 生成。
"""

from collections.abc import Callable, Iterable
from fractions import Fraction
from typing import Literal, NamedTuple

import numpy as np
import tqdm

from random_variable import FiniteDist

合成玉数量数组 = np.array([200, 300, 400, 500, 600, 800])


def 组合数(n: int, k: int) -> Fraction:
    """计算组合数 C(n, k)，返回精确的 Fraction"""
    if k < 0 or k > n:
        return Fraction(0)
    if k == 0 or k == n:
        return Fraction(1)

    # 优化：C(n, k) = C(n, n-k)，选择较小的 k
    k = min(k, n - k)

    numerator = 1
    denominator = 1
    for i in range(k):
        numerator *= n - i
        denominator *= i + 1
    return Fraction(numerator, denominator)


def 计算合成玉获取分布_有理数(抽数: int) -> np.ndarray:
    """
    计算合成玉获取分布，返回 Fraction 数组。

    返回长度为 6 的 numpy 数组 (dtype=object)，每个元素为 Fraction，
    表示获得对应面额合成玉的概率。
    """
    total_cards = 合成玉数量数组.size * 2
    total = 组合数(total_cards, 抽数)

    # 使用 Fraction 数组计算 pmf
    pk = np.empty(合成玉数量数组.size, dtype=object)
    prev_cdf = Fraction(0)

    for j in range(合成玉数量数组.size):
        k = 2 * (j + 1)
        cdf_j = 组合数(k, 抽数) / total
        pk[j] = cdf_j - prev_cdf
        prev_cdf = cdf_j

    return pk


def 计算合成玉获取分布(抽数: int) -> FiniteDist:
    """
    200, 300, 400, 500, 600, 800 合成玉各 2 张签，共 12 张签。
    从这 12 张签中抽取 `抽数` 张签，取最高的 1 张签作为合成玉获取数量。
    计算合成玉获取数量的概率分布。

    返回一个 `FiniteDist`，其支持索引 0..5 对应 `合成玉数量数组` 中的值。

    算法：令第 j 个值（j=0..5）对应前 k=2*(j+1) 张票（每个值两张），
    则 P(max <= 第 j 值) = C(k, 抽数) / C(12, 抽数)（当 抽数 <= k，否则为 0），
    因此 P(max == 第 j 值) = P(max <= 第 j 值) - P(max <= 第 (j-1) 值)。
    """
    pk_rational = 计算合成玉获取分布_有理数(抽数)
    # 转换为浮点数用于 FiniteDist
    pk_float = np.array([float(p) for p in pk_rational])
    return FiniteDist(pk=pk_float)


class 状态类(NamedTuple):
    当天可抽次数: Literal[2, 3]
    已获得合成玉数量: int


def 获取状态(
    *,
    当天可抽次数: Literal[2, 3],
    已获得合成玉数量: int,
) -> 状态类:
    return 状态类(
        当天可抽次数=当天可抽次数,
        已获得合成玉数量=min(已获得合成玉数量, 获得的合成玉数量上限),
    )


def 状态转移(起始状态: 状态类) -> list[tuple[状态类, Fraction]]:
    """返回状态转移列表，概率使用 Fraction 精确表示"""
    转移概率列表: list[tuple[状态类, Fraction]] = []

    起始可抽次数 = 起始状态.当天可抽次数
    起始已获得合成玉数量 = 起始状态.已获得合成玉数量

    for 当天获取的合成玉数量, 概率 in zip(合成玉数量数组, 合成玉获取分布[起始可抽次数]):
        下一天可抽次数 = 3 if 当天获取的合成玉数量 <= 300 else 2
        转移概率列表.append(
            (
                获取状态(
                    当天可抽次数=下一天可抽次数,
                    已获得合成玉数量=起始已获得合成玉数量 + 当天获取的合成玉数量,
                ),
                概率,
            )
        )

    转移概率列表 = [(目标状态, 概率) for 目标状态, 概率 in 转移概率列表 if 概率 > 0]
    assert sum(x[1] for x in 转移概率列表) == 1
    return 转移概率列表


def 构造状态转移矩阵(
    状态转移: Callable[[状态类], Iterable[tuple[状态类, Fraction]]],
) -> np.ndarray:
    """构造状态转移矩阵，使用 Fraction 精确表示概率。

    返回 dtype=object 的 numpy 数组，元素为 Fraction。
    """
    状态数量 = len(状态列表)
    # 使用 dtype=object 存储 Fraction
    矩阵 = np.zeros((状态数量, 状态数量), dtype=object)

    # 初始化为 Fraction(0)
    for i in range(状态数量):
        for j in range(状态数量):
            矩阵[i, j] = Fraction(0)

    for 起始状态序号, 起始状态 in tqdm.tqdm(list(enumerate(状态列表))):
        转移概率列表 = 状态转移(起始状态)
        for 目标状态, 概率 in 转移概率列表:
            目标状态序号 = 状态索引[目标状态]
            矩阵[起始状态序号, 目标状态序号] = 概率

    return 矩阵


合成玉获取分布 = {
    2: 计算合成玉获取分布_有理数(2),
    3: 计算合成玉获取分布_有理数(3),
}

print("合成玉获取分布（有理数）:")
for 抽数, pk in 合成玉获取分布.items():
    print(f"  抽{抽数}次: {[str(p) for p in pk]}")

天数上限 = 14
每天获得的合成玉上限 = 800
获得的合成玉数量上限 = 天数上限 * 每天获得的合成玉上限

状态列表: list[状态类] = []
状态列表.extend(
    状态类(当天可抽次数=当天可抽次数, 已获得合成玉数量=已获得合成玉数量)
    for 当天可抽次数 in (2, 3)
    for 已获得合成玉数量 in range(0, 获得的合成玉数量上限 + 1, 100)
)
状态数量: int = len(状态列表)
状态索引: dict[状态类, int] = {状态: i for i, 状态 in enumerate(状态列表)}

状态转移矩阵 = 构造状态转移矩阵(状态转移)
初始状态 = 获取状态(当天可抽次数=2, 已获得合成玉数量=0)
当前状态分布 = np.zeros(状态数量, dtype=object)

# 初始化为 Fraction
for i in range(状态数量):
    当前状态分布[i] = Fraction(0)
当前状态分布[状态索引[初始状态]] = Fraction(1)

历史状态分布 = np.zeros((天数上限 + 1, 状态数量), dtype=object)
for i in range(天数上限 + 1):
    for j in range(状态数量):
        历史状态分布[i, j] = Fraction(0)
历史状态分布[0] = 当前状态分布.copy()

print("开始计算状态转移...")
for i in tqdm.tqdm(range(天数上限)):
    # 使用 Fraction 进行矩阵乘法
    新状态分布 = np.zeros(状态数量, dtype=object)
    for j in range(状态数量):
        新状态分布[j] = Fraction(0)

    for j in range(状态数量):
        for k in range(状态数量):
            新状态分布[k] += 当前状态分布[j] * 状态转移矩阵[j, k]

    当前状态分布 = 新状态分布
    历史状态分布[i + 1] = 当前状态分布.copy()

pmf_rational = {}
print("计算最终分布...")
for 获取的合成玉数量 in tqdm.tqdm(range(0, 获得的合成玉数量上限 + 1, 100)):
    概率和 = Fraction(0)
    for j, 状态 in enumerate(状态列表):
        if 状态.已获得合成玉数量 == 获取的合成玉数量:
            概率和 += 历史状态分布[天数上限, j]
    pmf_rational[获取的合成玉数量] = 概率和

# 转换为浮点数数组用于 FiniteDist
pmf = np.zeros(获得的合成玉数量上限 + 1)
for 获取的合成玉数量, 概率 in pmf_rational.items():
    pmf[获取的合成玉数量] = float(概率)

最终合成玉获取分布 = FiniteDist(pk=pmf)

# 输出精确的有理数结果
print("\n精确的概率分布（前20个非零值）:")
计数 = 0
for 获取的合成玉数量 in sorted(pmf_rational.keys()):
    概率 = pmf_rational[获取的合成玉数量]
    if 概率 > 0:
        print(f"{获取的合成玉数量} {概率.numerator} {概率.denominator} {float(概率)}")
