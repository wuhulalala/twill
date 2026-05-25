# TLE：NV 已完成接口使用说明（按文末能力矩阵筛选）

> 本文只保留原文末尾“类别 / 扩展 / NV / Ascend / 清微”能力矩阵中，**NV 列明确标记为 `✓`** 的接口。
>
> 注意：原文 Roadmap 的“状态”列与文末能力矩阵之间存在表述差异，例如部分接口在 Roadmap 中属于“进行中”的功能组，但在文末逐接口矩阵的 NV 列中已经标记为 `✓`。本文严格按照用户指定的**文末 NV 列勾选结果**整理，不额外扩展。

## 1. 文末表格中 NV 已勾选的接口

| 类别 | NV 已勾选接口 | 主要用途 |
| --- | --- | --- |
| TLE-Lite | `tle.load(is_async=True)` | 为加载提供异步调度 hint |
| TLE-Lite | `tle.extract_tile` | 从大 tile 中提取子 tile |
| TLE-Lite | `tle.insert_tile` | 将子 tile 更新回大 tile |
| TLE-Lite | `tle.device_mesh` | 定义设备或 Block 的逻辑拓扑 |
| TLE-Lite | `tle.sharding` | 描述 Tensor 分片状态 |
| TLE-Lite | `tle.distributed_barrier` | 在指定 mesh / sub-mesh 上同步 |
| TLE-Lite | `tle.remote` | 获取远端分片或远端 buffer 句柄 |
| TLE-Lite | `tl.load (for local_ptr)` | 从 `local_ptr` 构造的本地指针读取数据 |
| TLE-Lite | `tl.store (for local_ptr)` | 向 `local_ptr` 构造的本地指针写入数据 |
| TLE-Lite | `tl.atomic_add/and/cas/max/min/or/xchg/xor (for local_ptr)` | 对本地 shared-memory pointer 执行原子操作 |
| TLE-Struct GPU | `tle.gpu.alloc` | 分配 GPU shared-memory buffer |
| TLE-Struct GPU | `tle.gpu.copy` | 在 global memory 与 GPU 本地 buffer 之间搬运数据 |
| TLE-Struct GPU | `tle.gpu.local_ptr` | 为本地 GPU buffer 构造指针视图 |
| TLE-Struct GPU | `tle.gpu.local_ptr(for remote)` | 为远端 GPU buffer 构造指针视图 |

## 2. 本文不保留的内容

下列能力没有纳入本说明：

- `tle.reshard`、`tle.distributed_dot`：文末 NV 列未标记 `✓`。
- `tle.pipe`：正文虽然给出了 GPU lowering 与示例，但文末 NV 完成矩阵未列出该接口。
- `tle.gpu.memory_space`：Roadmap 中提到 NV 完成，但文末逐接口 NV 勾选表中未列出；按本文筛选规则不纳入。
- TLE-Raw / MLIR Pybind：Roadmap 中写有 `NV：完成`，但文末逐接口 NV 勾选表未列入；按本文筛选规则不纳入。
- PyCUDA：原文 Roadmap 标记为 `NV：进行中`。
- DSA 与 Ascend 专属接口：不属于 NV 列已勾选能力。
- 所有性能数据、加速比、测试表格与排期信息。

---

## 3. 设计理念

### 3.1 TLE-Lite：轻量扩展 Triton

TLE-Lite 的核心思想是通过高层语义 hint 扩展 Triton，而不是要求开发者完全改变原有 kernel 编写方式。对于 NV 已勾选的 Lite 接口，主要体现为：

- 给数据加载增加异步调度提示；
- 用 tile 级接口避免手写复杂子区域索引逻辑；
- 以逻辑拓扑、分片标注和远程访问表达跨 Block 或设备的数据协同；
- 配合 `local_ptr` 对 shared memory 数据进行显式访问或原子更新。

### 3.2 TLE-Struct GPU：显式管理 GPU 本地数据路径

TLE-Struct GPU 面向需要更细粒度控制的 GPU kernel 优化场景。NV 已完成能力主要覆盖：

```text
Global Memory
    -> tle.gpu.copy
Shared Memory Buffer（tle.gpu.alloc）
    -> tle.gpu.local_ptr
tl.load / tl.store / tl.atomic_*
```

也就是说，开发者可以显式分配 shared memory、搬运 tile、构造本地指针，并在该指针上执行读写或原子操作。

---

## 4. `tle.load(is_async=True)`：异步加载 Hint

### 4.1 接口与用途

```python
tle.load(ptr, mask=None, other=None, is_async=False)
```

`tle.load` 保持 `tl.load` 的基本加载语义，同时允许通过 `is_async=True` 告诉编译器：该加载适合进行异步调度或与计算重叠。

### 4.2 带边界保护的异步加载

```python
offs = base + tl.arange(0, BLOCK)
mask = offs < n_elements

x = tle.load(
    x_ptr + offs,
    mask=mask,
    other=0.0,
    is_async=True,
)
```

### 4.3 在循环中表达加载与计算重叠

```python
for k in tl.range(0, K, BK, num_stages=2):
    a = tle.load(a_ptr + k * stride_a, is_async=True)
    b = tle.load(b_ptr + k * stride_b, is_async=True)
    acc = tl.dot(a, b, acc)
```

---

## 5. `tle.extract_tile` 与 `tle.insert_tile`：子 Tile 操作

### 5.1 用途

- `tle.extract_tile`：从一个输入 tile 中提取指定位置的子 tile。
- `tle.insert_tile`：将处理后的子 tile 写回原 tile 对应位置。

适用于局部激活、局部归一化、量化/反量化等处理流程，避免开发者自行编写复杂地址计算。

### 5.2 示例：对子 tile 做 ReLU 后写回

```python
# x: [4, 4]
# 提取 rows [2:4], cols [0:2] 的子 tile
sub = tle.extract_tile(x, index=[1, 0], shape=[2, 2])

sub = tl.maximum(sub, 0.0)

# 写回原 tile
x = tle.insert_tile(x, sub, index=[1, 0])
```

---

## 6. `tle.device_mesh`：定义逻辑拓扑

### 6.1 用途

`tle.device_mesh` 用于描述设备、Cluster 或 Block 之间的逻辑拓扑，为分片描述、远程访问与局部同步提供上下文。

### 6.2 示例：定义简单拓扑

```python
mesh = tle.device_mesh({
    "node": 2,
    "device": 4,
})
```

### 6.3 示例：包含 Block 层级的拓扑

```python
topology = {
    "node": [("node_x", 2), ("node_y", 2)],
    "device": 4,
    "block_cluster": [("cluster_x", 2), ("cluster_y", 2)],
    "block": 4,
}

mesh = tle.device_mesh(topology=topology)
```

---

## 7. `tle.sharding`：描述 Tensor 分片状态

### 7.1 用途

`tle.sharding` 用于标注一个逻辑 Tensor 在 mesh 上的分布方式。它描述数据状态，用于指导编译器后续检查和优化。

### 7.2 常见符号

| 符号 | 含义 |
| --- | --- |
| `tle.S(axis)` | 在指定 mesh 轴上 Split |
| `tle.B` | Broadcast / Replicate |
| `tle.P(axis)` | Partial，需要在指定轴上 Reduce |

### 7.3 示例

```python
mesh = tle.device_mesh({
    "device": 4,
    "block": 4,
})

x_spec = tle.sharding(
    mesh,
    split=["device"],
    partial=["block"],
)

x = tle.make_sharded_tensor(
    x_ptr,
    sharding=x_spec,
    shape=[M, K],
)
```

---

## 8. `tle.distributed_barrier` 与 `tle.remote`

### 8.1 `tle.distributed_barrier`

`tle.distributed_barrier(mesh)` 用于同步指定 mesh 或 sub-mesh 中的参与者，而不必扩大到无依赖关系的全部计算单元。

```python
tle.distributed_barrier(mesh)
```

### 8.2 `tle.remote`

`tle.remote` 用于获取远端 shard 中 tensor 或本地 buffer 的句柄，从而表达远程读取或写入。

```python
remote_x = tle.remote(
    x,
    shard_id=(next_rank,),
    scope=mesh,
)
```

### 8.3 示例：读取相邻 shard

```python
mesh = tle.device_mesh({"block": 8})

rank = tle.shard_id(mesh, "block")
next_rank = (rank + 1) % mesh.shape[0]

remote_x = tle.remote(
    x,
    shard_id=(next_rank,),
    scope=mesh,
)

neighbor_vals = tl.load(remote_x)

tle.distributed_barrier(mesh)
```

> 示例中使用了 `tle.shard_id` 来获取当前坐标；文末矩阵未单独列出该函数，因此本文仅将其作为原文示例中用于构造 `shard_id` 的辅助表达，不将其单列为“NV 已完成接口”。

---

## 9. `tle.gpu.alloc` 与 `tle.gpu.copy`：Shared Memory 数据搬运

### 9.1 `tle.gpu.alloc`

用于分配 GPU 本地 buffer，例如 shared memory tile：

```python
a_smem = tle.gpu.alloc(
    [BM, BK],
    dtype=tl.float16,
    layout=None,
    scope=tle.gpu.smem,
)
```

### 9.2 `tle.gpu.copy`

用于在 global memory 指针与 GPU 本地 buffer 之间显式搬运数据：

```python
tle.gpu.copy(
    a_ptrs,
    a_smem,
    [BM, BK],
)
```

### 9.3 典型数据路径

```python
a_smem = tle.gpu.alloc(
    [BM, BK],
    dtype=tl.float16,
    scope=tle.gpu.smem,
)

# Global Memory -> Shared Memory
tle.gpu.copy(a_ptrs, a_smem, [BM, BK])
```

---

## 10. `tle.gpu.local_ptr`：构造 Shared Memory Pointer View

### 10.1 接口

```python
tle.gpu.local_ptr(buffer, indices=None)
```

### 10.2 用途

`tle.gpu.local_ptr` 对 `tle.gpu.alloc` 返回的 GPU 本地 buffer 构建指针视图。得到的指针可用于文末 NV 已勾选的下游访问操作：

```python
tl.load
tl.store
tl.atomic_add / and / cas / max / min / or / xchg / xor
```

### 10.3 示例：一维切片读取

```python
smem = tle.gpu.alloc(
    [BLOCK],
    dtype=tl.float32,
    scope=tle.gpu.smem,
)

idx = offset + tl.arange(0, SLICE)
slice_ptr = tle.gpu.local_ptr(smem, (idx,))
vals = tl.load(slice_ptr)
```

### 10.4 示例：二维矩阵子切片读取

```python
smem_a = tle.gpu.alloc(
    [BM, BK],
    dtype=tl.float16,
    scope=tle.gpu.smem,
)

rows = tl.broadcast_to(tl.arange(0, BM)[:, None], (BM, KW))
cols = tl.broadcast_to(tl.arange(0, KW)[None, :] + k_start, (BM, KW))

a_slice = tle.gpu.local_ptr(smem_a, (rows, cols))
a_vals = tl.load(a_slice)
```

### 10.5 示例：将数据写入 Shared Memory

```python
smem = tle.gpu.alloc(
    [BLOCK],
    dtype=tl.float32,
    scope=tle.gpu.smem,
)

idx = tl.arange(0, BLOCK)
ptr = tle.gpu.local_ptr(smem, (idx,))

values = tl.zeros([BLOCK], dtype=tl.float32)
tl.store(ptr, values)
```

---

## 11. `tl.atomic_* (for local_ptr)`：Shared Memory 原子操作

### 11.1 已列入 NV 完成矩阵的原子操作

原文文末矩阵将以下 `local_ptr` 下游操作在 NV 列标记为 `✓`：

```python
tl.atomic_add
tl.atomic_and
tl.atomic_cas
tl.atomic_max
tl.atomic_min
tl.atomic_or
tl.atomic_xchg
tl.atomic_xor
```

原文正文实际给出的直接示例主要是 `tl.atomic_add`。

### 11.2 示例：同一 `local_ptr` 上执行 store / atomic_add / load

```python
smem_i32 = tle.gpu.alloc(
    [BLOCK],
    dtype=tl.int32,
    scope=tle.gpu.smem,
)

ptr = tle.gpu.local_ptr(
    smem_i32,
    (tl.arange(0, BLOCK),),
)

tl.store(ptr, tl.zeros([BLOCK], dtype=tl.int32))
tl.atomic_add(ptr, 1)
vals = tl.load(ptr)
```

含义：

1. 分配一个 `int32` 类型的 shared-memory 数组；
2. 构造对应位置的 pointer view；
3. 将数组初始化为 0；
4. 使用原子加法更新；
5. 加载更新后的值。

### 11.3 示例：直方图 / 分桶计数

```python
bins = 256

counts = tle.gpu.alloc(
    [bins],
    dtype=tl.int32,
    scope=tle.gpu.smem,
)

idx = tl.arange(0, BLOCK) % bins
count_ptr = tle.gpu.local_ptr(counts, (idx,))

tl.atomic_add(count_ptr, 1)
```

当多个元素映射到同一个 `idx` 时，多个执行单元会并发更新同一个桶。`tl.atomic_add` 用于避免普通写入导致的计数覆盖。

### 11.4 关于原子减法

原文没有列出 `tl.atomic_sub` 接口，也没有提供原子减法示例。

在语义上，整数计数器的递减通常可以写为：

```python
tl.atomic_add(count_ptr, -1)
```

但这一写法是依据 `atomic_add` 语义作出的使用推导，不是原文给出的 TLE 示例；实际可用性仍需结合类型与目标后端验证。

### 11.5 同步说明

原文说明：对 `local_ptr` 的 load-after-store hazard，TLE 后端 pass `TleInsertLocalPointerBarriers` 会自动插入 barrier；只有使用超出该 pass 覆盖范围的自定义同步模式时，才需要开发者手动管理额外同步。

---

## 12. `tle.gpu.local_ptr(for remote)`：远端 Shared Memory 指针

### 12.1 用途

`tle.gpu.local_ptr(for remote)` 用于对 `tle.remote(...)` 返回的远端 GPU buffer 构造指针视图。该能力允许当前 shard 读取或写入另一个 shard 所持有的 shared-memory 区域。

### 12.2 示例：读取远端 Shared Memory Tile

```python
smem = tle.gpu.alloc(
    [BM, BK],
    dtype=tl.float16,
    scope=tle.gpu.smem,
)

remote_smem = tle.remote(
    smem,
    shard_id=(next_rank,),
    scope=mesh,
)

rows = tl.broadcast_to(tl.arange(0, BM)[:, None], (BM, BK))
cols = tl.broadcast_to(tl.arange(0, BK)[None, :], (BM, BK))

remote_ptr = tle.gpu.local_ptr(remote_smem, (rows, cols))
vals = tl.load(remote_ptr)

tle.distributed_barrier(mesh)
```

跨 shard 的读取或写入若涉及顺序依赖，应配合 `tle.distributed_barrier(...)` 进行同步。
