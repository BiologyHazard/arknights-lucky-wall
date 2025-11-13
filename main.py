from collections.abc import Callable, Iterable
from typing import Literal, NamedTuple

import numpy as np
import scipy.sparse
import scipy.special
import tqdm

from plot_tools import draw_pmf_cdf_fig
from random_variable import FiniteDist

合成玉数量数组 = np.array([200, 300, 400, 500, 600, 800])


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

    total_cards = 合成玉数量数组.size * 2
    total = scipy.special.comb(total_cards, 抽数)
    cdf = scipy.special.comb(2 * np.arange(1, 合成玉数量数组.size + 1), 抽数) / total
    return FiniteDist(cdf=cdf)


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


def 状态转移(起始状态: 状态类) -> list[tuple[状态类, float]]:
    转移概率列表: list[tuple[状态类, float]] = []

    起始可抽次数 = 起始状态.当天可抽次数
    起始已获得合成玉数量 = 起始状态.已获得合成玉数量

    for 当天获取的合成玉数量, 概率 in zip(
        合成玉数量数组, 合成玉获取分布[起始可抽次数].pk
    ):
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
    assert np.isclose(sum(x[1] for x in 转移概率列表), 1)
    return 转移概率列表


def 构造状态转移矩阵(
    状态转移: Callable[[状态类], Iterable[tuple[状态类, float]]],
) -> scipy.sparse.csr_array:
    状态数量 = len(状态列表)
    row = []
    col = []
    data = []
    for 起始状态序号, 起始状态 in tqdm.tqdm(list(enumerate(状态列表))):
        转移概率列表 = 状态转移(起始状态)
        for 目标状态, 概率 in 转移概率列表:
            目标状态序号 = 状态索引[目标状态]
            row.append(起始状态序号)
            col.append(目标状态序号)
            data.append(概率)
    return scipy.sparse.csr_array((data, (row, col)), shape=(状态数量, 状态数量))


合成玉获取分布 = {
    2: 计算合成玉获取分布(2),
    3: 计算合成玉获取分布(3),
}

print(合成玉获取分布)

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
当前状态分布 = np.zeros(状态数量)
当前状态分布[状态索引[初始状态]] = 1
历史状态分布 = np.zeros((天数上限 + 1, 状态数量))
历史状态分布[0] = 当前状态分布

for i in range(天数上限):
    当前状态分布 = 当前状态分布 @ 状态转移矩阵
    历史状态分布[i + 1] = 当前状态分布

pmf = np.zeros(获得的合成玉数量上限 + 1)
for i, 获取的合成玉数量 in tqdm.tqdm(
    enumerate(range(0, 获得的合成玉数量上限 + 1, 100))
):
    pmf[获取的合成玉数量] = sum(
        历史状态分布[天数上限, j]
        for j, 状态 in enumerate(状态列表)
        if 状态.已获得合成玉数量 == 获取的合成玉数量
    )

最终合成玉获取分布 = FiniteDist(pk=pmf)

draw_pmf_cdf_fig(
    最终合成玉获取分布,
    title="14天内获得合成玉数量分布",
    x_max=None,
    save=True,
)
