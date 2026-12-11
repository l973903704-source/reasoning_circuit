
这个实验是复现Claude的clt流程 
https://proceedings.iclr.cc/paper_files/paper/2026/file/c7b5a35ea98b62512a869c19ea7b03cb-Paper-Conference.pdf 这个很像

#现在开始忘掉之前的内容。从头想过




https://transformer-circuits.pub/2024/crosscoders/index.html

https://transformer-circuits.pub/2025/attribution-graphs/methods.html
再思考一下features



https://transformer-circuits.pub/2021/framework/index.html#analyzing-a-two-layer-model

https://already-clean.goodfire.com/  （这个理论似乎也没有强论据）

现在来想一个新的实验方案，先看看其他人的方法，比如上面那个随笔里面，怎么发现一个neuron会在有“pr”或者表示pr的字符串甚至是含有pr的孟加拉语的时候激活，这里用的方法是什么？

每个神经元其实似乎集合的东西都有一定的共性（怎么发现的，怎么证明的，怎么实验的）。

那么features还存在吗？还是说与神经元是看问题的两个不同角度？？？

再有新问题：如何操作一个神经元？？？transformer里面的其他部件都有什么用？？进入mlp之前都发生了什么？？

电路角度or神经元角度干预？？有何不一样？  （似乎是两套阵营，一套基于superposition，认为神经元不是最小可读单位，引入feature来描述；另一套就是同个作者的觉得神经元其实是可读的，可以直接研究神经元，另外解出feature这一步其实是多余的）

原作者说过去的观测工具已经老了，那现在有什么新工具新指标？？？

在研究一下电路要怎么发现


attribution graphs 研究what neurons write to the residual stream and what they read from it
