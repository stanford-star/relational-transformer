use crate::common::{
    ArchivedAdj, ArchivedEdge, ArchivedNode, ArchivedOffsets, ArchivedSemType, ArchivedTableType,
    Offsets, SemType, TableInfo,
};
use clap::Parser;
use dashmap::DashMap;
#[cfg(feature = "vecdb")]
use faiss::index::io::{IoFlags, read_index_with_flags};
#[cfg(feature = "vecdb")]
use faiss::index::{Index as FaissIndex, IndexImpl};
use half::bf16;
use indicatif::{ProgressBar, ProgressStyle};
use itertools::izip;
use memmap2::{Mmap, MmapOptions};
use numpy::PyArray1;
use pyo3::IntoPyObjectExt;
use pyo3::PyObject;
use pyo3::PyResult;
use pyo3::Python;
use pyo3::{pyclass, pymethods};
use rand::prelude::*;
use rand::seq::index;
use rayon::prelude::*;
use rkyv::rancor::Error;
use rkyv::vec::ArchivedVec;
use std::alloc;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs;
use std::io::{BufReader, Read};
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::str;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Once, OnceLock, Weak};
use std::time::{Duration, Instant};

#[cfg(unix)]
type FileStamp = (u64, u64, u64, i64, i64, i64, i64);
#[cfg(not(unix))]
type FileStamp = (u64, u128);

fn file_stamp(path: &Path) -> Option<FileStamp> {
    let md = fs::metadata(path).ok()?;
    #[cfg(unix)]
    {
        Some((
            md.dev(),
            md.ino(),
            md.len(),
            md.mtime(),
            md.mtime_nsec(),
            md.ctime(),
            md.ctime_nsec(),
        ))
    }
    #[cfg(not(unix))]
    {
        let mtime = md
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos());
        Some((md.len(), mtime))
    }
}

#[derive(Hash, Eq, PartialEq, Clone)]
struct DatasetCacheKey {
    pre_path: PathBuf,
    embedder: String,
    vector_db_path: Option<PathBuf>,
    vector_db_tables: Vec<String>,
    vector_db_stamps: Vec<(Option<FileStamp>, Option<FileStamp>)>,
    meta_bytes: Option<Vec<u8>>,
    file_stamps: [Option<FileStamp>; 9],
}

fn dataset_cache() -> &'static Mutex<HashMap<DatasetCacheKey, Weak<Dataset>>> {
    static CACHE: OnceLock<Mutex<HashMap<DatasetCacheKey, Weak<Dataset>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

struct SampleConfig<'a> {
    local_ctx_size_list: &'a [usize],
    bfs_width_list: &'a [usize],
    prefer_latest_list: &'a [bool],
    context_seed: u64,
}

unsafe fn alloc_zeroed_vec<T>(len: usize) -> Vec<T> {
    if len == 0 {
        return Vec::new();
    }
    let layout = alloc::Layout::array::<T>(len).unwrap();
    let ptr = unsafe { alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        alloc::handle_alloc_error(layout);
    }
    unsafe { Vec::from_raw_parts(ptr as *mut T, len, len) }
}

fn fmt_thousands(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, c) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            out.push('_');
        }
        out.push(c);
    }
    out.chars().rev().collect()
}

#[derive(Debug)]
enum BuildError {
    MissingTargetCol,
    NanTargetValue,
}

const TIMEOUT_MSG: &str = "timeout_per_item exceeded";

#[inline]
fn check_deadline(deadline: Instant) {
    if Instant::now() >= deadline {
        panic!("{}", TIMEOUT_MSG);
    }
}

fn panic_msg(info: &(dyn std::any::Any + Send)) -> &str {
    info.downcast_ref::<String>()
        .map(|s| s.as_str())
        .or_else(|| info.downcast_ref::<&str>().copied())
        .unwrap_or("unknown panic")
}

fn quiet_timeout_panics() {
    static HOOK: Once = Once::new();
    HOOK.call_once(|| {
        let default = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if panic_msg(info.payload()) != TIMEOUT_MSG {
                default(info);
            }
        }));
    });
}

const DEADLINE_CHECK_EVERY: usize = 1024;

const DRAW_BUDGET: usize = 2;

const MISSING_TARGET_CELL: usize = usize::MAX;

struct TableBuckets {
    buckets: Vec<(i32, bool, Vec<u32>)>,
    exact: bool,
}

const BUCKET_EXACT_MAX_LEN: usize = 16_384;
const MEGA_HUB_MIN_LEN: usize = 262_144;
const P2F_CACHE_MAX_ELEMS: usize = 64_000_000;
const P2F_STATS_DIM: usize = 8;

struct Vecs {
    node_idxs: Vec<i32>,
    f2p_nbr_idxs: Vec<i32>,
    table_name_idxs: Vec<i32>,
    col_name_idxs: Vec<i32>,
    class_value_idxs: Vec<i32>,
    col_name_values: Vec<bf16>,
    sem_types: Vec<i32>,
    number_values: Vec<bf16>,
    text_values: Vec<bf16>,
    datetime_values: Vec<bf16>,
    datetime_values_f32: Vec<f32>,
    p2f_stats: Vec<f32>,
    timestamps_i64: Vec<i64>,
    is_targets: Vec<bool>,
    is_task_nodes: Vec<bool>,
    is_padding: Vec<bool>,
    timestamps: Vec<i32>,

    seed_node_idxs: Vec<i32>,
    bfs_depths: Vec<i32>,

    batch_mask: Vec<bool>,
    seq_len: usize,
    max_f2p_nbrs: usize,
}

struct Slices<'a> {
    node_idxs: &'a mut [i32],
    f2p_nbr_idxs: &'a mut [i32],
    table_name_idxs: &'a mut [i32],
    col_name_idxs: &'a mut [i32],
    class_value_idxs: &'a mut [i32],
    col_name_values: &'a mut [bf16],
    sem_types: &'a mut [i32],
    number_values: &'a mut [bf16],
    text_values: &'a mut [bf16],
    datetime_values: &'a mut [bf16],
    datetime_values_f32: &'a mut [f32],
    p2f_stats: &'a mut [f32],
    timestamps_i64: &'a mut [i64],
    is_targets: &'a mut [bool],
    is_task_nodes: &'a mut [bool],
    is_padding: &'a mut [bool],
    timestamps: &'a mut [i32],
    seed_node_idxs: &'a mut [i32],
    bfs_depths: &'a mut [i32],
}

impl Vecs {
    fn new(
        bs: usize,
        seq_len: usize,
        d_text: usize,
        max_f2p_nbrs: usize,
        emit_p2f_stats: bool,
    ) -> Self {
        let l = bs * seq_len;
        Self {
            node_idxs: vec![-1; l],
            f2p_nbr_idxs: vec![-1; l * max_f2p_nbrs],
            table_name_idxs: vec![0; l],
            col_name_idxs: vec![0; l],
            class_value_idxs: vec![-1; l],
            col_name_values: unsafe { alloc_zeroed_vec(l * d_text) },
            sem_types: vec![0; l],
            number_values: unsafe { alloc_zeroed_vec(l) },
            text_values: unsafe { alloc_zeroed_vec(l * d_text) },
            datetime_values: unsafe { alloc_zeroed_vec(l) },
            datetime_values_f32: vec![0.0; l],
            p2f_stats: if emit_p2f_stats {
                vec![0.0; l * P2F_STATS_DIM]
            } else {
                Vec::new()
            },
            timestamps_i64: vec![i64::MIN; l],
            is_targets: vec![false; l],
            is_task_nodes: vec![false; l],
            is_padding: vec![true; l],
            timestamps: vec![i32::MIN; l],
            seed_node_idxs: vec![-1; l],
            bfs_depths: vec![-1; l],

            batch_mask: vec![true; bs],
            seq_len,
            max_f2p_nbrs,
        }
    }

    fn chunks_exact_mut(
        &mut self,
        seq_len: usize,
        d_text: usize,
        max_f2p_nbrs: usize,
    ) -> impl Iterator<Item = Slices<'_>> {
        let bs = self.batch_mask.len();
        let st_iter = if self.p2f_stats.is_empty() {
            (0..bs).map(|_| &mut [][..]).collect::<Vec<_>>().into_iter()
        } else {
            self.p2f_stats
                .chunks_exact_mut(seq_len * P2F_STATS_DIM)
                .collect::<Vec<_>>()
                .into_iter()
        };
        izip!(
            self.node_idxs.chunks_exact_mut(seq_len),
            self.f2p_nbr_idxs.chunks_exact_mut(seq_len * max_f2p_nbrs),
            self.table_name_idxs.chunks_exact_mut(seq_len),
            self.col_name_idxs.chunks_exact_mut(seq_len),
            self.class_value_idxs.chunks_exact_mut(seq_len),
            self.col_name_values.chunks_exact_mut(seq_len * d_text),
            self.sem_types.chunks_exact_mut(seq_len),
            self.number_values.chunks_exact_mut(seq_len),
            self.text_values.chunks_exact_mut(seq_len * d_text),
            self.datetime_values.chunks_exact_mut(seq_len),
            self.datetime_values_f32.chunks_exact_mut(seq_len),
            st_iter,
            self.timestamps_i64.chunks_exact_mut(seq_len),
            self.is_targets.chunks_exact_mut(seq_len),
            self.is_task_nodes.chunks_exact_mut(seq_len),
            self.is_padding.chunks_exact_mut(seq_len),
            self.timestamps.chunks_exact_mut(seq_len),
            self.seed_node_idxs.chunks_exact_mut(seq_len),
            self.bfs_depths.chunks_exact_mut(seq_len)
        )
        .map(
            |(
                node_idxs,
                f2p_nbr_idxs,
                table_name_idxs,
                col_name_idxs,
                class_value_idxs,
                col_name_values,
                sem_types,
                number_values,
                text_values,
                datetime_values,
                datetime_values_f32,
                p2f_stats,
                timestamps_i64,
                is_targets,
                is_task_nodes,
                is_padding,
                timestamps,
                seed_node_idxs,
                bfs_depths,
            )| Slices {
                node_idxs,
                f2p_nbr_idxs,
                table_name_idxs,
                col_name_idxs,
                class_value_idxs,
                col_name_values,
                sem_types,
                number_values,
                text_values,
                datetime_values,
                datetime_values_f32,
                p2f_stats,
                timestamps_i64,
                is_targets,
                is_task_nodes,
                is_padding,
                timestamps,
                seed_node_idxs,
                bfs_depths,
            },
        )
    }
    fn into_pyobject<'a>(self, py: Python<'a>) -> PyResult<Vec<PyObject>> {
        let mut out = vec![
            ("node_idxs", PyArray1::from_vec(py, self.node_idxs))
                .into_py_any(py)
                .unwrap(),
            ("f2p_nbr_idxs", PyArray1::from_vec(py, self.f2p_nbr_idxs))
                .into_py_any(py)
                .unwrap(),
            (
                "table_name_idxs",
                PyArray1::from_vec(py, self.table_name_idxs),
            )
                .into_py_any(py)
                .unwrap(),
            ("col_name_idxs", PyArray1::from_vec(py, self.col_name_idxs))
                .into_py_any(py)
                .unwrap(),
            (
                "class_value_idxs",
                PyArray1::from_vec(py, self.class_value_idxs),
            )
                .into_py_any(py)
                .unwrap(),
            (
                "col_name_values",
                PyArray1::from_vec(py, self.col_name_values),
            )
                .into_py_any(py)
                .unwrap(),
            ("sem_types", PyArray1::from_vec(py, self.sem_types))
                .into_py_any(py)
                .unwrap(),
            ("number_values", PyArray1::from_vec(py, self.number_values))
                .into_py_any(py)
                .unwrap(),
            ("text_values", PyArray1::from_vec(py, self.text_values))
                .into_py_any(py)
                .unwrap(),
            (
                "datetime_values",
                PyArray1::from_vec(py, self.datetime_values),
            )
                .into_py_any(py)
                .unwrap(),
            (
                "datetime_values_f32",
                PyArray1::from_vec(py, self.datetime_values_f32),
            )
                .into_py_any(py)
                .unwrap(),
            ("timestamps_i64", PyArray1::from_vec(py, self.timestamps_i64))
                .into_py_any(py)
                .unwrap(),
            ("is_targets", PyArray1::from_vec(py, self.is_targets))
                .into_py_any(py)
                .unwrap(),
            ("is_task_nodes", PyArray1::from_vec(py, self.is_task_nodes))
                .into_py_any(py)
                .unwrap(),
            ("is_padding", PyArray1::from_vec(py, self.is_padding))
                .into_py_any(py)
                .unwrap(),
            ("timestamps", PyArray1::from_vec(py, self.timestamps))
                .into_py_any(py)
                .unwrap(),
            (
                "seed_node_idxs",
                PyArray1::from_vec(py, self.seed_node_idxs),
            )
                .into_py_any(py)
                .unwrap(),
            ("bfs_depths", PyArray1::from_vec(py, self.bfs_depths))
                .into_py_any(py)
                .unwrap(),
            ("batch_mask", PyArray1::from_vec(py, self.batch_mask))
                .into_py_any(py)
                .unwrap(),
            ("seq_len", self.seq_len).into_py_any(py).unwrap(),
            ("max_f2p_nbrs", self.max_f2p_nbrs).into_py_any(py).unwrap(),
        ];
        if !self.p2f_stats.is_empty() {
            out.push(
                ("p2f_stats", PyArray1::from_vec(py, self.p2f_stats))
                    .into_py_any(py)
                    .unwrap(),
            );
        }
        Ok(out)
    }
}

#[cfg(feature = "vecdb")]
struct VectorDbEntry {
    node_idx_offset: i32,
    dim: usize,
    num_rows: usize,
    vectors_mmap: Mmap,
    index: Mutex<IndexImpl>,
}

#[cfg(feature = "vecdb")]
unsafe impl Send for VectorDbEntry {}
#[cfg(feature = "vecdb")]
unsafe impl Sync for VectorDbEntry {}

struct Dataset {
    mmap: Mmap,
    text_mmap: Mmap,
    p2f_adj_mmap: Mmap,
    offsets: Vec<i64>,
    table_info: HashMap<String, TableInfo>,
    timestamps_us_mmap: Option<Mmap>,
    label_times_us_mmap: Option<Mmap>,
    node_seeds_mmap: Option<Mmap>,
    label_time_tables: HashSet<String>,
    explicit_lt_table_name_idxs: Vec<i32>,
    mclf_targets: HashSet<(String, i32)>,
    meta_max_f2p_nbrs: Option<usize>,
    mmap_populated: bool,
    p2f_table_cache: DashMap<i32, Arc<TableBuckets>>,
    p2f_table_cache_elems: AtomicUsize,
    p2f_stats_cache: DashMap<(i32, i64), [f32; P2F_STATS_DIM]>,

    #[cfg(feature = "vecdb")]
    vector_db: Option<HashMap<String, VectorDbEntry>>,
}

impl Dataset {
    fn assert_max_f2p_nbrs(&self, db_name: &str, max_f2p_nbrs: usize) {
        if let Some(required) = self.meta_max_f2p_nbrs {
            assert!(
                max_f2p_nbrs >= required,
                "db {} has up to {} f2p neighbors per node, exceeding max_f2p_nbrs={}",
                db_name,
                required,
                max_f2p_nbrs,
            );
        }
    }

    fn has_label_times(&self) -> bool {
        self.label_times_us_mmap.is_some()
    }

    fn table_has_explicit_label_time(&self, table_name_idx: i32) -> bool {
        self.explicit_lt_table_name_idxs.contains(&table_name_idx)
    }

    fn table_name_has_explicit_label_time(&self, table_name: &str) -> bool {
        self.label_time_tables.contains(table_name)
    }

    fn node_ts_us(&self, idx: i32) -> Option<i64> {
        if let Some(m) = &self.timestamps_us_mmap {
            let (pref, vals, suf) = unsafe { m.align_to::<i64>() };
            assert!(pref.is_empty() && suf.is_empty());
            let v = vals[idx as usize];
            if v == i64::MIN { None } else { Some(v) }
        } else {
            get_node(self, idx)
                .timestamp
                .as_ref()
                .map(|t| i32::from(*t) as i64 * 1_000_000)
        }
    }

    fn node_vis_us(&self, idx: i32) -> Option<i64> {
        if let Some(m) = &self.label_times_us_mmap {
            let (pref, vals, suf) = unsafe { m.align_to::<i64>() };
            assert!(pref.is_empty() && suf.is_empty());
            let v = vals[idx as usize];
            if v == i64::MIN { None } else { Some(v) }
        } else {
            self.node_ts_us(idx)
        }
    }

    fn node_seed(&self, idx: i32) -> Option<u64> {
        let m = self.node_seeds_mmap.as_ref()?;
        let (pref, vals, suf) = unsafe { m.align_to::<u64>() };
        assert!(pref.is_empty() && suf.is_empty());
        Some(vals[idx as usize])
    }
}

struct Item {
    dataset_idx: i32,
    node_idx: i32,
    table_name: String,
}

#[pyclass]
pub struct Sampler {
    global_rank: usize,
    local_rank: usize,
    world_size: usize,
    datasets: HashMap<String, Arc<Dataset>>,
    items: Vec<Item>,
    local_ctx_size_list: Vec<usize>,
    bfs_width_list: Vec<usize>,

    num_walks: usize,
    walk_length: usize,

    prefer_latest_list: Vec<bool>,
    mask_prob_max: f64,
    step: u64,
    stride: u64,
    d_text: usize,
    max_f2p_nbrs: usize,
    allow_missing_targets: bool,
    p2f_latest: bool,
    p2f_stratify: bool,
    p2f_detail_dfs: bool,
    emit_p2f_stats: bool,

    shuffle_seed: u64,

    context_seed: u64,
    target_columns: Vec<i32>,
    target_sem_types: Vec<i32>,
    columns_to_drop: Vec<Vec<i32>>,

    cutoff_timestamps: Vec<Option<i64>>,
    items_per_task: i64,
    dataset_tuples: Vec<(String, String, i32, i32)>,
    table_ranges: Vec<(i32, i32)>,
    table_range_sorted: Vec<bool>,
    quiet: bool,

    legacy_boolean: bool,

    timeout_per_item: f64,
    num_timeouts: AtomicUsize,

    #[cfg_attr(not(feature = "vecdb"), allow(dead_code))]
    vector_db_path: Option<String>,
}

#[pymethods]
impl Sampler {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        dataset_tuples: Vec<(String, String, i32, i32)>,
        global_rank: usize,
        local_rank: usize,
        world_size: usize,
        local_ctx_size_list: Vec<usize>,
        bfs_width_list: Vec<usize>,
        num_walks: usize,
        walk_length: usize,
        prefer_latest_list: Vec<bool>,
        mask_prob_max: f64,
        embedder: &str,
        pre_dir: String,
        d_text: usize,
        shuffle_seed: u64,
        context_seed: u64,
        target_columns: Vec<i32>,
        columns_to_drop: Vec<Vec<i32>>,
        cutoff_timestamps: Vec<Option<i64>>,
        items_per_task: i64,
        quiet: bool,
        ignore_data_errors: bool,
        num_prev_skipped: usize,
        mmap_populate: bool,
        legacy_boolean: bool,
        timeout_per_item: f64,
        vector_db_path: Option<String>,
        max_f2p_nbrs: usize,
        allow_missing_targets: bool,
        p2f_latest: bool,
        p2f_stratify: bool,
        p2f_detail_dfs: bool,
        emit_p2f_stats: bool,
    ) -> Self {
        py.allow_threads(|| {
            Self::new_impl(
                dataset_tuples,
                global_rank,
                local_rank,
                world_size,
                local_ctx_size_list,
                bfs_width_list,
                num_walks,
                walk_length,
                prefer_latest_list,
                mask_prob_max,
                embedder,
                pre_dir,
                d_text,
                shuffle_seed,
                context_seed,
                target_columns,
                columns_to_drop,
                cutoff_timestamps,
                items_per_task,
                quiet,
                ignore_data_errors,
                num_prev_skipped,
                mmap_populate,
                legacy_boolean,
                timeout_per_item,
                vector_db_path,
                max_f2p_nbrs,
                allow_missing_targets,
                p2f_latest,
                p2f_stratify,
                p2f_detail_dfs,
                emit_p2f_stats,
            )
        })
    }

    #[getter]
    fn num_items(&self) -> usize {
        self.items.len()
    }

    fn batch_py(
        &mut self,
        py: Python<'_>,
        batch_idx: Option<usize>,
        bs: usize,
        ctx_size: usize,
    ) -> PyResult<Vec<PyObject>> {
        let vecs = match batch_idx {
            Some(idx) => {
                let cfg = self.default_config();
                py.allow_threads(|| self.batch(Some(idx), 0, bs, ctx_size, &cfg))
            }
            None => {
                let step = self.step;
                let cfg = self.default_config();
                let r = py.allow_threads(|| self.batch(None, step, bs, ctx_size, &cfg));
                self.step += self.stride;
                r
            }
        };
        vecs.into_pyobject(py)
    }

    #[allow(clippy::too_many_arguments)]
    fn batch_with_config_py(
        &self,
        py: Python<'_>,
        batch_idx: usize,
        bs: usize,
        ctx_size: usize,
        local_ctx_size: usize,
        bfs_width: usize,
        prefer_latest: bool,
        context_seed: u64,
    ) -> PyResult<Vec<PyObject>> {
        assert!(
            local_ctx_size >= 1 && local_ctx_size <= ctx_size,
            "local_ctx_size={} must be in [1, {}]",
            local_ctx_size,
            ctx_size
        );
        assert!(bfs_width >= 1, "bfs_width must be >= 1, got {}", bfs_width);
        let hashed_seed: u64 = StdRng::seed_from_u64(context_seed).random();
        let lcs = [local_ctx_size];
        let bw = [bfs_width];
        let pl = [prefer_latest];
        let cfg = SampleConfig {
            local_ctx_size_list: &lcs,
            bfs_width_list: &bw,
            prefer_latest_list: &pl,
            context_seed: hashed_seed,
        };
        let vecs = py.allow_threads(|| self.batch(Some(batch_idx), 0, bs, ctx_size, &cfg));
        vecs.into_pyobject(py)
    }

    fn batch_for_nodes_py(
        &self,
        py: Python<'_>,
        node_idxs: Vec<i32>,
        dataset_idx: usize,
        ctx_size: usize,
    ) -> PyResult<Vec<PyObject>> {
        let bs = node_idxs.len();
        let table_name = &self.dataset_tuples[dataset_idx].1;
        let mut vecs = Vecs::new(
            bs,
            ctx_size,
            self.d_text,
            self.max_f2p_nbrs,
            self.emit_p2f_stats,
        );
        let cfg = self.default_config();

        py.allow_threads(|| {
            let timeout = Duration::from_secs_f64(self.timeout_per_item);
            vecs.chunks_exact_mut(ctx_size, self.d_text, self.max_f2p_nbrs)
                .enumerate()
                .par_bridge()
                .for_each(|(i, mut slices)| {
                    let item = Item {
                        dataset_idx: dataset_idx as i32,
                        node_idx: node_idxs[i],
                        table_name: table_name.clone(),
                    };
                    let deadline = Instant::now() + timeout;
                    self.seq_build(
                        &item,
                        &mut slices,
                        0,
                        ctx_size,
                        deadline,
                        self.allow_missing_targets,
                        &cfg,
                    )
                    .unwrap_or_else(|e| {
                        panic!(
                            "batch_for_nodes_py failed for node {}: {e:?}",
                            item.node_idx
                        )
                    });
                });
        });

        vecs.into_pyobject(py)
    }

    fn set_step_py(&mut self, step: u64) {
        self.step = step;
    }

    fn set_stride_py(&mut self, stride: u64) {
        self.stride = stride;
    }

    fn set_mask_prob_max_py(&mut self, mask_prob_max: f64) {
        self.mask_prob_max = mask_prob_max;
    }

    #[getter]
    fn local_ctx_size(&self) -> usize {
        self.local_ctx_size_list[0]
    }

    #[getter]
    fn d_text(&self) -> usize {
        self.d_text
    }

    #[getter]
    fn max_f2p_nbrs(&self) -> usize {
        self.max_f2p_nbrs
    }
}

impl Sampler {
    #[allow(clippy::too_many_arguments)]
    fn new_impl(
        dataset_tuples: Vec<(String, String, i32, i32)>,
        global_rank: usize,
        local_rank: usize,
        world_size: usize,
        local_ctx_size_list: Vec<usize>,
        bfs_width_list: Vec<usize>,
        num_walks: usize,
        walk_length: usize,
        prefer_latest_list: Vec<bool>,
        mask_prob_max: f64,
        embedder: &str,
        pre_dir: String,
        d_text: usize,
        shuffle_seed: u64,
        context_seed: u64,
        target_columns: Vec<i32>,
        columns_to_drop: Vec<Vec<i32>>,
        cutoff_timestamps: Vec<Option<i64>>,
        items_per_task: i64,
        quiet: bool,
        ignore_data_errors: bool,
        num_prev_skipped: usize,
        mmap_populate: bool,
        legacy_boolean: bool,
        timeout_per_item: f64,
        vector_db_path: Option<String>,
        max_f2p_nbrs: usize,
        allow_missing_targets: bool,
        p2f_latest: bool,
        p2f_stratify: bool,
        p2f_detail_dfs: bool,
        emit_p2f_stats: bool,
    ) -> Self {
        let embedder_ref = embedder;

        assert_eq!(
            cutoff_timestamps.len(),
            dataset_tuples.len(),
            "cutoff_timestamps must have one entry per task"
        );
        assert!(
            max_f2p_nbrs >= 1,
            "max_f2p_nbrs must be >= 1, got {}",
            max_f2p_nbrs
        );

        let mut db_to_tables: HashMap<String, Vec<String>> = HashMap::new();
        for (db_name, table_name, _, _) in dataset_tuples.iter() {
            let entry = db_to_tables.entry(db_name.clone()).or_default();
            if !entry.iter().any(|t| t == table_name) {
                entry.push(table_name.clone());
            }
        }

        let mut mmap_opts = MmapOptions::new();
        if mmap_populate {
            mmap_opts.populate();
        }

        let pb = make_pb(
            db_to_tables.len() as u64,
            "loading databases",
            local_rank == 0 && !quiet,
        );

        let vector_db_path_ref = vector_db_path.as_deref();

        let try_load = |db_name: &String, table_names: &Vec<String>| {
            let compute = std::panic::AssertUnwindSafe(|| {
                Self::load_dataset(
                    db_name,
                    table_names,
                    &pre_dir,
                    &mmap_opts,
                    mmap_populate,
                    embedder_ref,
                    vector_db_path_ref,
                    max_f2p_nbrs,
                )
            });
            let r = if ignore_data_errors {
                std::panic::catch_unwind(compute).ok()
            } else {
                Some(compute())
            };
            pb.inc(1);
            if r.is_none() && local_rank == 0 && !quiet {
                eprintln!(
                    "\n\x1b[31mskipping db {}: cannot load its preprocessed files \
                     from {}\x1b[0m",
                    db_name, pre_dir,
                );
            }
            r
        };
        let datasets: HashMap<String, Arc<Dataset>> = if db_to_tables.len() > 1 {
            db_to_tables
                .par_iter()
                .filter_map(|(db_name, table_names)| try_load(db_name, table_names))
                .collect()
        } else {
            db_to_tables
                .iter()
                .filter_map(|(db_name, table_names)| try_load(db_name, table_names))
                .collect()
        };
        pb.finish_and_clear();

        let (
            dataset_tuples,
            target_columns,
            target_sem_types,
            columns_to_drop,
            cutoff_timestamps,
            table_ranges,
            table_range_sorted,
            rust_skipped,
        ) = {
            let mut kept_tuples: Vec<(String, String, i32, i32)> = Vec::new();
            let mut kept_targets: Vec<i32> = Vec::new();
            let mut kept_target_sem_types: Vec<i32> = Vec::new();
            let mut kept_drops: Vec<Vec<i32>> = Vec::new();
            let mut kept_cutoffs: Vec<Option<i64>> = Vec::new();
            let mut kept_ranges: Vec<(i32, i32)> = Vec::new();
            let mut kept_sorted: Vec<bool> = Vec::new();
            let mut skipped: usize = 0;
            for (i, tuple) in dataset_tuples.into_iter().enumerate() {
                let (ref db_name, ref table_name, _, _) = tuple;
                let datasets_ref = &datasets;
                let db = db_name.clone();
                let table = table_name.clone();
                let target_col = target_columns[i];
                let compute = std::panic::AssertUnwindSafe(|| {
                    let dataset = datasets_ref.get(&db).unwrap_or_else(|| {
                        panic!("db {} was dropped (its files could not be loaded)", db)
                    });
                    let mut range_start = i32::MAX;
                    let mut range_end = i32::MIN;
                    let mut total_nodes = 0i32;
                    for (key, info) in &dataset.table_info {
                        if let Some(colon_pos) = key.rfind(':')
                            && &key[..colon_pos] == table.as_str()
                            && info.num_nodes > 0
                        {
                            range_start = range_start.min(info.node_idx_offset);
                            range_end = range_end.max(info.node_idx_offset + info.num_nodes);
                            total_nodes += info.num_nodes;
                        }
                    }
                    assert!(
                        range_start < range_end,
                        "table {} has no usable rows in db {}",
                        table,
                        db,
                    );
                    let is_sorted = dataset.table_name_has_explicit_label_time(&table)
                        && total_nodes == range_end - range_start
                        && (range_start..range_end)
                            .map(|idx| dataset.node_vis_us(idx).unwrap_or(i64::MIN))
                            .is_sorted();
                    let mut target_sem_type =
                        if dataset.mclf_targets.contains(&(table.clone(), target_col)) {
                            SemType::Text as i32
                        } else {
                            SemType::Number as i32
                        };
                    for nidx in range_start..range_end {
                        let node = get_node(dataset, nidx);
                        if let Some(pos) = node
                            .col_name_idxs
                            .iter()
                            .position(|&c| i32::from(c) == target_col)
                        {
                            target_sem_type = match node.sem_types[pos] {
                                ArchivedSemType::Boolean if !legacy_boolean => {
                                    SemType::Number as i32
                                }
                                ref sem => sem.clone() as i32,
                            };
                            break;
                        }
                    }
                    ((range_start, range_end), is_sorted, target_sem_type)
                });
                let result = if ignore_data_errors {
                    std::panic::catch_unwind(compute)
                } else {
                    Ok(compute())
                };
                match result {
                    Ok((range, is_sorted, target_sem_type)) => {
                        kept_tuples.push(tuple);
                        kept_targets.push(target_columns[i]);
                        kept_target_sem_types.push(target_sem_type);
                        kept_drops.push(columns_to_drop[i].clone());
                        kept_cutoffs.push(cutoff_timestamps[i]);
                        kept_ranges.push(range);
                        kept_sorted.push(is_sorted);
                    }
                    Err(panic_info) => {
                        if local_rank == 0 && !quiet {
                            let msg = panic_info
                                .downcast_ref::<String>()
                                .map(|s| s.as_str())
                                .or_else(|| panic_info.downcast_ref::<&str>().copied())
                                .unwrap_or("unknown panic");
                            eprintln!(
                                "\n\x1b[31mskipping task {}/{}: {}\x1b[0m",
                                db_name, table_name, msg
                            );
                        }
                        skipped += 1;
                    }
                }
            }
            (
                kept_tuples,
                kept_targets,
                kept_target_sem_types,
                kept_drops,
                kept_cutoffs,
                kept_ranges,
                kept_sorted,
                skipped,
            )
        };
        assert!(
            !dataset_tuples.is_empty(),
            "All tasks were skipped due to errors, cannot proceed."
        );
        assert!(
            !local_ctx_size_list.is_empty(),
            "local_ctx_size_list must be non-empty"
        );
        assert!(
            !bfs_width_list.is_empty(),
            "bfs_width_list must be non-empty"
        );
        assert!(
            !prefer_latest_list.is_empty(),
            "prefer_latest_list must be non-empty"
        );
        let mut sampler = Self {
            global_rank,
            local_rank,
            world_size,
            datasets,
            items: Vec::new(),
            local_ctx_size_list,
            bfs_width_list,
            num_walks,
            walk_length,
            prefer_latest_list,
            mask_prob_max,
            step: 0,
            stride: 1,
            d_text,
            max_f2p_nbrs,
            allow_missing_targets,
            p2f_latest,
            p2f_stratify,
            p2f_detail_dfs,
            emit_p2f_stats,
            shuffle_seed: StdRng::seed_from_u64(shuffle_seed).random(),
            context_seed: StdRng::seed_from_u64(context_seed).random(),
            target_columns,
            target_sem_types,
            columns_to_drop,
            cutoff_timestamps,
            items_per_task,
            dataset_tuples,
            table_ranges,
            table_range_sorted,
            quiet,
            legacy_boolean,
            timeout_per_item,
            num_timeouts: AtomicUsize::new(0),
            vector_db_path,
        };
        quiet_timeout_panics();
        sampler.create_items();
        if sampler.local_rank == 0 && !sampler.quiet {
            let num_dbs = sampler
                .dataset_tuples
                .iter()
                .map(|(db, _, _, _)| db)
                .collect::<std::collections::HashSet<_>>()
                .len();
            let num_tasks = sampler.dataset_tuples.len();
            let num_items = sampler.items.len();
            let num_skipped = num_prev_skipped + rust_skipped;
            println!(
                "\ndata stats: \x1b[1m{}\x1b[0m dbs, \x1b[1m{}\x1b[0m tasks, \x1b[1m{}\x1b[0m items, \x1b[1m{}\x1b[0m skipped",
                fmt_thousands(num_dbs),
                fmt_thousands(num_tasks),
                fmt_thousands(num_items),
                fmt_thousands(num_skipped),
            );
        }
        sampler
    }

    fn default_config(&self) -> SampleConfig<'_> {
        SampleConfig {
            local_ctx_size_list: &self.local_ctx_size_list,
            bfs_width_list: &self.bfs_width_list,
            prefer_latest_list: &self.prefer_latest_list,
            context_seed: self.context_seed,
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(feature = "vecdb"), allow(unused_variables))]
    fn load_dataset(
        db_name: &str,
        table_names: &[String],
        pre_dir: &str,
        mmap_opts: &MmapOptions,
        mmap_populate: bool,
        embedder_ref: &str,
        vector_db_path: Option<&str>,
        max_f2p_nbrs: usize,
    ) -> (String, Arc<Dataset>) {
        let pre_path = format!("{}/{}", pre_dir, db_name);
        let pre_path_buf = PathBuf::from(&pre_path);
        let canon_pre_path = fs::canonicalize(&pre_path_buf).unwrap_or(pre_path_buf.clone());
        let canon_vdb = vector_db_path.map(|p| {
            let pb = PathBuf::from(p);
            fs::canonicalize(&pb).unwrap_or(pb)
        });
        let mut vdb_tables: Vec<String> = if vector_db_path.is_some() {
            let mut t = table_names.to_vec();
            t.sort();
            t.dedup();
            t
        } else {
            Vec::new()
        };
        let vector_db_stamps: Vec<(Option<FileStamp>, Option<FileStamp>)> =
            if let Some(root) = vector_db_path {
                let db_dir = PathBuf::from(root).join(db_name);
                vdb_tables
                    .iter()
                    .map(|table| {
                        (
                            file_stamp(&db_dir.join(format!("{table}.index"))),
                            file_stamp(&db_dir.join(format!("{table}_vectors.bin"))),
                        )
                    })
                    .collect()
            } else {
                Vec::new()
            };
        let meta_path = format!("{}/meta.json", pre_path);
        let meta_bytes = fs::read(&meta_path).ok();
        let text_name = format!("text_emb_{}.bin", embedder_ref);
        let file_stamps = [
            file_stamp(&pre_path_buf.join("nodes.rkyv")),
            file_stamp(&pre_path_buf.join("offsets.rkyv")),
            file_stamp(&pre_path_buf.join("p2f_adj.rkyv")),
            file_stamp(&pre_path_buf.join("table_info.json")),
            file_stamp(&pre_path_buf.join("column_index.json")),
            file_stamp(&pre_path_buf.join(&text_name)),
            file_stamp(&pre_path_buf.join("timestamps_us.bin")),
            file_stamp(&pre_path_buf.join("label_times_us.bin")),
            file_stamp(&pre_path_buf.join("node_seeds.bin")),
        ];
        let cache_key = DatasetCacheKey {
            pre_path: canon_pre_path,
            embedder: embedder_ref.to_string(),
            vector_db_path: canon_vdb,
            vector_db_tables: std::mem::take(&mut vdb_tables),
            vector_db_stamps,
            meta_bytes: meta_bytes.clone(),
            file_stamps,
        };
        {
            let guard = dataset_cache().lock().unwrap();
            if let Some(ds) = guard.get(&cache_key).and_then(Weak::upgrade)
                && (!mmap_populate || ds.mmap_populated)
            {
                drop(guard);
                ds.assert_max_f2p_nbrs(db_name, max_f2p_nbrs);
                return (db_name.to_owned(), ds);
            }
        }

        let meta_json: Option<serde_json::Value> = meta_bytes.as_deref().map(|bytes| {
            serde_json::from_slice(bytes)
                .unwrap_or_else(|e| panic!("failed to parse {meta_path}: {e}"))
        });
        let meta_max_f2p_nbrs = meta_json
            .as_ref()
            .and_then(|m| m.get("max_f2p_nbrs"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        if let Some(required) = meta_max_f2p_nbrs {
            assert!(
                max_f2p_nbrs >= required,
                "db {} has up to {} f2p neighbors per node, exceeding max_f2p_nbrs={}",
                db_name,
                required,
                max_f2p_nbrs,
            );
        }

        let nodes_path = format!("{}/nodes.rkyv", pre_path);
        let file = fs::File::open(&nodes_path).unwrap();
        let mmap = unsafe { mmap_opts.map(&file).unwrap() };

        let text_path = format!("{}/text_emb_{}.bin", pre_path, embedder_ref);
        let text_file = fs::File::open(&text_path).unwrap();
        let text_mmap = unsafe { mmap_opts.map(&text_file).unwrap() };

        let offsets_path = format!("{}/offsets.rkyv", pre_path);
        let file = fs::File::open(&offsets_path).unwrap();
        let mut bytes = Vec::new();
        BufReader::new(file).read_to_end(&mut bytes).unwrap();
        let archived = rkyv::access::<ArchivedOffsets, Error>(&bytes).unwrap();
        let offsets = rkyv::deserialize::<Offsets, Error>(archived).unwrap();
        let offsets = offsets.offsets;
        let num_nodes = offsets.len().saturating_sub(1);

        let p2f_adj_path = format!("{}/p2f_adj.rkyv", pre_path);
        let p2f_adj_file = fs::File::open(&p2f_adj_path).unwrap();
        let p2f_adj_mmap = unsafe { mmap_opts.map(&p2f_adj_file).unwrap() };

        let table_info_path = format!("{}/table_info.json", pre_path);
        let table_info_file = fs::File::open(&table_info_path).unwrap();
        let table_info: HashMap<String, TableInfo> =
            serde_json::from_reader(BufReader::new(table_info_file)).unwrap();

        let expected_sidecar_bytes = num_nodes * std::mem::size_of::<i64>();
        let map_opt = |filename: &str| -> Option<Mmap> {
            let p = format!("{}/{}", pre_path, filename);
            fs::File::open(&p).ok().map(|f| {
                let m = unsafe { mmap_opts.map(&f).unwrap() };
                assert_eq!(
                    m.len(),
                    expected_sidecar_bytes,
                    "sidecar {}/{} has {} bytes, expected {} for {} nodes",
                    db_name,
                    filename,
                    m.len(),
                    expected_sidecar_bytes,
                    num_nodes,
                );
                m
            })
        };
        let timestamps_us_mmap = map_opt("timestamps_us.bin");
        let label_times_us_mmap = map_opt("label_times_us.bin");
        let node_seeds_mmap = map_opt("node_seeds.bin");

        let label_time_tables: HashSet<String> = match meta_json
            .as_ref()
            .and_then(|m| m.get("label_time_tables"))
            .and_then(|v| v.as_array())
        {
            Some(arr) => arr
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect(),
            None if label_times_us_mmap.is_some() => table_info
                .keys()
                .filter_map(|k| k.rsplit_once(':'))
                .filter(|(_, split)| *split != "Db")
                .map(|(tbl, _)| tbl.to_string())
                .collect(),
            None => HashSet::new(),
        };
        let mut explicit_lt_table_name_idxs: Vec<i32> = Vec::new();
        for (key, info) in &table_info {
            if info.num_nodes > 0
                && let Some((tbl, _)) = key.rsplit_once(':')
                && label_time_tables.contains(tbl)
            {
                let start = offsets[info.node_idx_offset as usize] as usize;
                let end = offsets[info.node_idx_offset as usize + 1] as usize;
                let archived = rkyv::access::<ArchivedNode, Error>(&mmap[start..end]).unwrap();
                let tidx: i32 = archived.table_name_idx.into();
                if !explicit_lt_table_name_idxs.contains(&tidx) {
                    explicit_lt_table_name_idxs.push(tidx);
                }
            }
        }

        #[cfg(not(feature = "vecdb"))]
        assert!(
            vector_db_path.is_none(),
            "vector_db_path is set but rustler was built without the 'vecdb' \
             feature; rebuild with `--features vecdb`"
        );

        #[cfg(feature = "vecdb")]
        let vector_db = vector_db_path.map(|root| {
            let mut entries: HashMap<String, VectorDbEntry> = HashMap::new();
            for table in table_names {
                let index_path = format!("{}/{}/{}.index", root, db_name, table);
                let vectors_path = format!("{}/{}/{}_vectors.bin", root, db_name, table);

                let node_idx_offset = table_info
                    .iter()
                    .filter(|(key, _)| key.rsplit_once(':').map(|(t, _)| t) == Some(table.as_str()))
                    .map(|(_, info)| info.node_idx_offset)
                    .min()
                    .unwrap_or_else(|| {
                        panic!("table {} not found in table_info for db {}", table, db_name,)
                    });

                let faiss_index =
                    read_index_with_flags(&index_path, IoFlags::MEM_MAP | IoFlags::READ_ONLY)
                        .unwrap_or_else(|e| {
                            panic!("failed to load FAISS index {}: {}", index_path, e)
                        });
                let dim = faiss_index.d() as usize;

                let vecs_file = fs::File::open(&vectors_path).unwrap_or_else(|e| {
                    panic!("failed to open vectors file {}: {}", vectors_path, e)
                });
                let vectors_mmap = unsafe { mmap_opts.map(&vecs_file).unwrap() };
                let bytes = vectors_mmap.len();
                assert!(
                    bytes % (dim * std::mem::size_of::<f32>()) == 0,
                    "vectors file {} size ({} bytes) is not a multiple of dim*4={}",
                    vectors_path,
                    bytes,
                    dim * std::mem::size_of::<f32>(),
                );
                let num_rows = bytes / (dim * std::mem::size_of::<f32>());

                entries.insert(
                    table.clone(),
                    VectorDbEntry {
                        node_idx_offset,
                        dim,
                        num_rows,
                        vectors_mmap,
                        index: Mutex::new(faiss_index),
                    },
                );
            }
            entries
        });

        let col_index: HashMap<String, i32> = fs::File::open(format!("{}/column_index.json", pre_path))
            .ok()
            .and_then(|f| serde_json::from_reader(BufReader::new(f)).ok())
            .unwrap_or_default();
        let mut mclf_targets: HashSet<(String, i32)> = HashSet::new();
        if let Some(tasks) = meta_json
            .as_ref()
            .and_then(|m| m.get("tasks"))
            .and_then(|v| v.as_array())
        {
            for t in tasks {
                if t.get("task_type").and_then(|v| v.as_str()) == Some("multiclass_classification")
                    && let Some(tc) = t.get("target_col").and_then(|v| v.as_str())
                {
                    if let Some(name) = t.get("name").and_then(|v| v.as_str())
                        && let Some(&cidx) = col_index.get(&format!("{tc} of {name}"))
                    {
                        mclf_targets.insert((name.to_string(), cidx));
                    }
                    if t.get("kind").and_then(|v| v.as_str()) == Some("autocomplete")
                        && let Some(et) = t.get("entity_table").and_then(|v| v.as_str())
                        && let Some(&cidx) = col_index.get(&format!("{tc} of {et}"))
                    {
                        mclf_targets.insert((et.to_string(), cidx));
                    }
                }
            }
        }

        let ds = Arc::new(Dataset {
            mmap,
            text_mmap,
            p2f_adj_mmap,
            offsets,
            table_info,
            timestamps_us_mmap,
            label_times_us_mmap,
            node_seeds_mmap,
            label_time_tables,
            explicit_lt_table_name_idxs,
            mclf_targets,
            meta_max_f2p_nbrs,
            mmap_populated: mmap_populate,
            p2f_table_cache: DashMap::new(),
            p2f_table_cache_elems: AtomicUsize::new(0),
            p2f_stats_cache: DashMap::new(),
            #[cfg(feature = "vecdb")]
            vector_db,
        });
        let mut guard = dataset_cache().lock().unwrap();
        guard.retain(|_, v| v.strong_count() > 0);
        if let Some(existing) = guard.get(&cache_key).and_then(Weak::upgrade)
            && (!mmap_populate || existing.mmap_populated)
        {
            return (db_name.to_owned(), existing);
        }
        guard.insert(cache_key, Arc::downgrade(&ds));
        (db_name.to_owned(), ds)
    }

    fn create_items(&mut self) {
        self.items.clear();

        let pb = make_pb(
            self.dataset_tuples.len() as u64,
            "subsampling tasks",
            self.local_rank == 0 && !self.quiet,
        );

        for (i, &(_, ref table_name, node_idx_offset, num_nodes)) in
            self.dataset_tuples.iter().enumerate()
        {
            let num_to_sample = if self.items_per_task == -1 {
                num_nodes as usize
            } else {
                (num_nodes as usize).min(self.items_per_task as usize)
            };

            let rng_seed = self.shuffle_seed + (i as u64);
            let mut rng = StdRng::seed_from_u64(rng_seed);

            let sampled_indices = index::sample(&mut rng, num_nodes as usize, num_to_sample);

            for idx in sampled_indices.iter() {
                let node_idx = node_idx_offset + idx as i32;
                self.items.push(Item {
                    dataset_idx: i as i32,
                    node_idx,
                    table_name: table_name.clone(),
                });
            }
            pb.inc(1);
        }
        pb.finish_and_clear();

        let mut rng = StdRng::seed_from_u64(self.shuffle_seed);
        self.items.shuffle(&mut rng);
    }

    fn len(&self, bs: usize) -> usize {
        self.items.len().div_ceil(bs * self.world_size)
    }

    fn batch(
        &self,
        batch_idx: Option<usize>,
        step: u64,
        bs: usize,
        ctx_size: usize,
        cfg: &SampleConfig<'_>,
    ) -> Vecs {
        match batch_idx {
            Some(idx) => {
                let offset = self.global_rank * bs + idx * bs * self.world_size;
                let mut vecs = Vecs::new(
                    bs,
                    ctx_size,
                    self.d_text,
                    self.max_f2p_nbrs,
                    self.emit_p2f_stats,
                );

                for (i, m) in vecs.batch_mask.iter_mut().enumerate() {
                    *m = offset + i < self.items.len();
                }

                let timeout = Duration::from_secs_f64(self.timeout_per_item);
                let timed_out: Vec<bool> = vecs
                    .chunks_exact_mut(ctx_size, self.d_text, self.max_f2p_nbrs)
                    .enumerate()
                    .map(|(i, mut slices)| {
                        let j = offset + i;
                        if j >= self.items.len() {
                            return false;
                        }
                        let item = &self.items[j];
                        let deadline = Instant::now() + timeout;
                        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            self.seq_build(
                                item,
                                &mut slices,
                                0,
                                ctx_size,
                                deadline,
                                self.allow_missing_targets,
                                cfg,
                            )
                        }));
                        let reason = match caught {
                            Ok(Ok(())) => return false,
                            Ok(Err(e)) => format!("{e:?}"),
                            Err(p) if panic_msg(&*p) == TIMEOUT_MSG => self.timeout_reason(),
                            Err(p) => panic_msg(&*p).to_string(),
                        };
                        slices.is_targets.fill(false);
                        slices.is_padding.fill(true);
                        let db_name = &self.dataset_tuples[item.dataset_idx as usize].0;
                        eprintln!(
                            "\n\x1b[31meval: dropping item (db={}, table={}, node_idx={}) from the metrics: {reason}\x1b[0m",
                            db_name, item.table_name, item.node_idx
                        );
                        true
                    })
                    .collect();
                for (i, &failed) in timed_out.iter().enumerate() {
                    if failed {
                        vecs.batch_mask[i] = false;
                    }
                }
                vecs
            }
            None => {
                let mut rng = StdRng::seed_from_u64(
                    (cfg.context_seed + step).wrapping_add(0xE0E0_E0E0_E0E0_E0E0),
                );

                let mut vecs = Vecs::new(
                    bs,
                    ctx_size,
                    self.d_text,
                    self.max_f2p_nbrs,
                    self.emit_p2f_stats,
                );

                vecs.batch_mask.iter_mut().for_each(|m| *m = true);

                let global_bs = bs * self.world_size;
                let global_indices: Vec<usize> = (0..global_bs)
                    .map(|_| rng.random_range(0..self.items.len()))
                    .collect();

                vecs.chunks_exact_mut(ctx_size, self.d_text, self.max_f2p_nbrs)
                    .enumerate()
                    .for_each(|(i, slices)| {
                        let j = self.global_rank * bs + i;
                        let item = &self.items[global_indices[j]];
                        self.seq(item, global_indices[j], slices, step, ctx_size, cfg);
                    });
                vecs
            }
        }
    }

    fn timeout_reason(&self) -> String {
        let n = self.num_timeouts.fetch_add(1, Ordering::Relaxed) + 1;
        format!(
            "building its context took longer than timeout_per_item={}s (timeouts so far on this worker: {n}). \
             Neighborhoods of very high-degree nodes are slow to sample: raise timeout_per_item, \
             or lower local_ctx_size / bfs_width",
            self.timeout_per_item
        )
    }

    fn seq(
        &self,
        item: &Item,
        item_idx: usize,
        mut slices: Slices,
        step: u64,
        ctx_len: usize,
        cfg: &SampleConfig<'_>,
    ) {
        let mut current_item = item;
        let mut retry_seed = item_idx as u64;
        let timeout = Duration::from_secs_f64(self.timeout_per_item);
        loop {
            let deadline = Instant::now() + timeout;
            let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.seq_build(
                    current_item,
                    &mut slices,
                    step,
                    ctx_len,
                    deadline,
                    false,
                    cfg,
                )
            }));
            match caught {
                Ok(Ok(())) => break,
                Ok(Err(_)) => {}
                Err(panic_info) => {
                    let msg = match panic_msg(&*panic_info) {
                        TIMEOUT_MSG => format!(
                            "{}; drawing another item instead, which is harmless unless frequent",
                            self.timeout_reason()
                        ),
                        m => m.to_string(),
                    };
                    let db_name = &self.dataset_tuples[current_item.dataset_idx as usize].0;
                    let target_column = self.target_columns[current_item.dataset_idx as usize];
                    eprintln!(
                        "\n\x1b[31mskipping item {item_idx} (db={}, table={}, target_node_idx={}, target_column_idx={}, step={step}, ctx_len={ctx_len}): {msg}\x1b[0m",
                        db_name, current_item.table_name, current_item.node_idx, target_column
                    );
                }
            }
            slices.is_targets.fill(false);
            slices.is_padding.fill(true);
            let next_idx = StdRng::seed_from_u64(retry_seed).random_range(0..self.items.len());
            current_item = &self.items[next_idx];
            retry_seed = next_idx as u64;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn seq_build(
        &self,
        item: &Item,
        slices: &mut Slices,
        step: u64,
        ctx_len: usize,
        deadline: Instant,
        allow_missing_target: bool,
        cfg: &SampleConfig<'_>,
    ) -> Result<(), BuildError> {
        check_deadline(deadline);
        let db_name = &self.dataset_tuples[item.dataset_idx as usize].0;
        let dataset = &self.datasets[db_name];
        let target_column = self.target_columns[item.dataset_idx as usize];
        let target_sem_type = self.target_sem_types[item.dataset_idx as usize];
        let columns_to_drop = &self.columns_to_drop[item.dataset_idx as usize];
        let cutoff = self.cutoff_timestamps[item.dataset_idx as usize];

        let target_node_idx = item.node_idx;
        let target_node = get_node(dataset, target_node_idx);

        let target_cell_i = match target_node
            .col_name_idxs
            .iter()
            .position(|&col_idx| i32::from(col_idx) == target_column)
        {
            Some(i) => {
                let is_nan = match &target_node.sem_types[i] {
                    ArchivedSemType::Number => f32::from(target_node.number_values[i]).is_nan(),
                    ArchivedSemType::DateTime => f32::from(target_node.datetime_values[i]).is_nan(),
                    ArchivedSemType::Boolean => f32::from(target_node.boolean_values[i]).is_nan(),
                    ArchivedSemType::Text => false,
                };
                if is_nan {
                    if allow_missing_target {
                        MISSING_TARGET_CELL
                    } else {
                        return Err(BuildError::NanTargetValue);
                    }
                } else {
                    i
                }
            }
            None => {
                if allow_missing_target {
                    MISSING_TARGET_CELL
                } else {
                    return Err(BuildError::MissingTargetCol);
                }
            }
        };

        let step_seed: u64 = StdRng::seed_from_u64(cfg.context_seed + step).random();
        let item_seed: u64 = dataset
            .node_seed(target_node_idx)
            .unwrap_or(target_node_idx as u64);

        let mut seq_rng = StdRng::seed_from_u64(step_seed.wrapping_add(item_seed));
        let mask_prob = seq_rng.random::<f64>() * self.mask_prob_max;

        let valid_local_ctx_size_list: Vec<usize> = cfg
            .local_ctx_size_list
            .iter()
            .copied()
            .filter(|&l| l <= ctx_len)
            .collect();
        assert!(
            !valid_local_ctx_size_list.is_empty(),
            "No local_ctx_size in {:?} is <= ctx_len={}",
            cfg.local_ctx_size_list,
            ctx_len
        );
        let local_ctx_size =
            valid_local_ctx_size_list[seq_rng.random_range(0..valid_local_ctx_size_list.len())];
        let bfs_width = cfg.bfs_width_list[seq_rng.random_range(0..cfg.bfs_width_list.len())];
        let prefer_latest =
            cfg.prefer_latest_list[seq_rng.random_range(0..cfg.prefer_latest_list.len())];

        #[cfg(feature = "vecdb")]
        let use_vector_db = self.vector_db_path.is_some();
        #[cfg(not(feature = "vecdb"))]
        let use_vector_db = false;
        let mut p2f_count_cache: HashMap<i32, usize> = HashMap::new();
        let visit_counts = if !use_vector_db && self.num_walks > 0 {
            self.compute_visit_counts(
                dataset,
                target_node_idx,
                target_node,
                item_seed,
                self.num_walks,
                self.walk_length,
                step_seed,
                cutoff,
                deadline,
                &mut p2f_count_cache,
            )
        } else {
            HashMap::new()
        };

        let mut visited_sorted: Vec<i32> = visit_counts.keys().copied().collect();
        let priority: HashMap<i32, u64> = visited_sorted
            .iter()
            .map(|&n| {
                let nseed = dataset.node_seed(n).unwrap_or(n as u64);
                (
                    n,
                    StdRng::seed_from_u64(step_seed.wrapping_add(nseed)).random::<u64>(),
                )
            })
            .collect();
        check_deadline(deadline);
        if prefer_latest {
            let ts_of: HashMap<i32, Option<i64>> = visited_sorted
                .iter()
                .map(|&n| (n, dataset.node_ts_us(n)))
                .collect();
            visited_sorted.sort_by(|a, b| {
                ts_of[b]
                    .cmp(&ts_of[a])
                    .then_with(|| visit_counts[b].cmp(&visit_counts[a]))
                    .then_with(|| priority[a].cmp(&priority[b]))
            });
        } else {
            visited_sorted.sort_by(|a, b| {
                visit_counts[b]
                    .cmp(&visit_counts[a])
                    .then_with(|| priority[a].cmp(&priority[b]))
            });
        }
        check_deadline(deadline);

        let (range_start, range_end) = self.table_ranges[item.dataset_idx as usize];
        let target_bound = temporal_bound_us(dataset.node_ts_us(target_node_idx), cutoff);
        let effective_end = if self.table_range_sorted[item.dataset_idx as usize] {
            let n = (range_end - range_start) as usize;
            let mut lo = 0usize;
            let mut hi = n;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if node_quotable_us(dataset, range_start + mid as i32, target_node_idx, target_bound)
                {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            range_start + lo as i32
        } else {
            range_end
        };
        let total_table = (effective_end - range_start) as usize;
        let fallback_seed = step_seed
            .wrapping_add(item_seed)
            .wrapping_add(0xA5A5_A5A5_A5A5_A5A5);

        let mut visited_in_ctx: HashSet<i32> = HashSet::with_capacity(ctx_len);
        let mut visited_at_depth: HashMap<i32, usize> = HashMap::with_capacity(ctx_len);
        let mut node_p2f_stats: Option<HashMap<i32, [f32; P2F_STATS_DIM]>> =
            if self.emit_p2f_stats {
                Some(HashMap::with_capacity(128))
            } else {
                None
            };

        let mut cells_to_add: Vec<(i32, usize, i32, i32, i32)> = Vec::with_capacity(ctx_len);

        let mut bfs_rng = StdRng::seed_from_u64(
            step_seed
                .wrapping_add(item_seed)
                .wrapping_add(0xB0B0_B0B0_B0B0_B0B0),
        );

        cells_to_add.push((
            target_node_idx,
            target_cell_i,
            target_column,
            target_node_idx,
            0,
        ));

        'fill_ctx: {
            if extend_with_seed_bfs(
                self,
                dataset,
                target_node_idx,
                target_node_idx,
                target_node,
                target_column,
                columns_to_drop,
                cutoff,
                local_ctx_size,
                bfs_width,
                prefer_latest,
                ctx_len,
                &mut bfs_rng,
                &mut visited_at_depth,
                &mut visited_in_ctx,
                &mut cells_to_add,
                Some(&mut p2f_count_cache),
                node_p2f_stats.as_mut(),
                deadline,
            ) {
                break 'fill_ctx;
            }

            let mut tier1_seen: HashSet<i32> = HashSet::new();
            if use_vector_db {
                #[cfg(feature = "vecdb")]
                {
                    let entry = dataset
                        .vector_db
                        .as_ref()
                        .expect("vector_db_path is set but dataset.vector_db was not loaded")
                        .get(item.table_name.as_str())
                        .unwrap_or_else(|| {
                            panic!(
                                "vector_db has no FAISS entry for table '{}'",
                                item.table_name
                            )
                        });
                    let mut vdb = VectorDbStream::new(entry, dataset, target_node_idx, cutoff);
                    while let Some(seed_node_idx) = vdb.next(dataset) {
                        check_deadline(deadline);
                        if seed_label_missing(get_node(dataset, seed_node_idx), target_column) {
                            continue;
                        }
                        if extend_with_seed_bfs(
                            self,
                            dataset,
                            seed_node_idx,
                            target_node_idx,
                            target_node,
                            target_column,
                            columns_to_drop,
                            cutoff,
                            local_ctx_size,
                            bfs_width,
                            prefer_latest,
                            ctx_len,
                            &mut bfs_rng,
                            &mut visited_at_depth,
                            &mut visited_in_ctx,
                            &mut cells_to_add,
                            Some(&mut p2f_count_cache),
                            node_p2f_stats.as_mut(),
                            deadline,
                        ) {
                            break 'fill_ctx;
                        }
                    }
                }
            } else {
                for &seed_node_idx in visited_sorted.iter() {
                    check_deadline(deadline);
                    if seed_label_missing(get_node(dataset, seed_node_idx), target_column) {
                        continue;
                    }
                    if extend_with_seed_bfs(
                        self,
                        dataset,
                        seed_node_idx,
                        target_node_idx,
                        target_node,
                        target_column,
                        columns_to_drop,
                        cutoff,
                        local_ctx_size,
                        bfs_width,
                        prefer_latest,
                        ctx_len,
                        &mut bfs_rng,
                        &mut visited_at_depth,
                        &mut visited_in_ctx,
                        &mut cells_to_add,
                        Some(&mut p2f_count_cache),
                        node_p2f_stats.as_mut(),
                        deadline,
                    ) {
                        break 'fill_ctx;
                    }
                }
            }
            if use_vector_db {
                break 'fill_ctx;
            }
            for &n in visit_counts.keys() {
                tier1_seen.insert(n);
            }

            if total_table == 0 {
                break 'fill_ctx;
            }

            let remaining_cells = ctx_len.saturating_sub(cells_to_add.len());
            let fallback_amount = std::cmp::min(remaining_cells, total_table);
            if fallback_amount == 0 {
                break 'fill_ctx;
            }

            let pool_size = if prefer_latest {
                std::cmp::min(
                    total_table,
                    fallback_amount.saturating_mul(PREFER_LATEST_OVERSAMPLE),
                )
            } else {
                fallback_amount
            };
            let mut fallback_rng = StdRng::seed_from_u64(fallback_seed);
            let fallback_offsets = index::sample(&mut fallback_rng, total_table, pool_size);
            check_deadline(deadline);
            let mut fallback_order: Vec<i32> = fallback_offsets
                .iter()
                .map(|off| range_start + off as i32)
                .collect();
            if prefer_latest {
                fallback_order.retain(|&n| {
                    if n == target_node_idx || tier1_seen.contains(&n) {
                        return false;
                    }
                    let node = get_node(dataset, n);
                    node_quotable_us(dataset, n, target_node_idx, target_bound)
                        && !seed_label_missing(node, target_column)
                });
                check_deadline(deadline);
                let ts_of: HashMap<i32, Option<i64>> = fallback_order
                    .iter()
                    .map(|&n| (n, dataset.node_ts_us(n)))
                    .collect();
                let prio: HashMap<i32, u64> = fallback_order
                    .iter()
                    .map(|&n| {
                        let nseed = dataset.node_seed(n).unwrap_or(n as u64);
                        (
                            n,
                            StdRng::seed_from_u64(step_seed.wrapping_add(nseed)).random::<u64>(),
                        )
                    })
                    .collect();
                fallback_order
                    .sort_by(|a, b| ts_of[b].cmp(&ts_of[a]).then_with(|| prio[a].cmp(&prio[b])));
                fallback_order.truncate(fallback_amount);
            }
            for seed_node_idx in fallback_order {
                check_deadline(deadline);
                if seed_node_idx == target_node_idx {
                    continue;
                }
                if tier1_seen.contains(&seed_node_idx) {
                    continue;
                }

                let seed_node = get_node(dataset, seed_node_idx);

                if !node_quotable_us(dataset, seed_node_idx, target_node_idx, target_bound) {
                    continue;
                }
                if seed_label_missing(seed_node, target_column) {
                    continue;
                }
                if extend_with_seed_bfs(
                    self,
                    dataset,
                    seed_node_idx,
                    target_node_idx,
                    target_node,
                    target_column,
                    columns_to_drop,
                    cutoff,
                    local_ctx_size,
                    bfs_width,
                    prefer_latest,
                    ctx_len,
                    &mut bfs_rng,
                    &mut visited_at_depth,
                    &mut visited_in_ctx,
                    &mut cells_to_add,
                    Some(&mut p2f_count_cache),
                    node_p2f_stats.as_mut(),
                    deadline,
                ) {
                    break 'fill_ctx;
                }
            }
        }

        let mut rng = StdRng::seed_from_u64(
            step_seed
                .wrapping_add(item_seed)
                .wrapping_add(0xC0C0_C0C0_C0C0_C0C0),
        );
        let mut seq_i = 0;
        let mut last_node_idx: i32 = -1;
        let mut cached_node: Option<&ArchivedNode> = None;
        for &(node_idx, cell_i, _col_idx, seed_node_idx, depth) in cells_to_add.iter() {
            check_deadline(deadline);
            if seq_i >= ctx_len {
                break;
            }

            if node_idx != last_node_idx {
                cached_node = Some(get_node(dataset, node_idx));
                last_node_idx = node_idx;
            }

            self.add_single_cell(
                dataset,
                cached_node.unwrap(),
                cell_i,
                target_node_idx,
                target_column,
                target_sem_type,
                &mut rng,
                &mut seq_i,
                slices,
                mask_prob,
                seed_node_idx,
                depth,
                node_p2f_stats.as_ref().and_then(|m| m.get(&node_idx)),
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_visit_counts(
        &self,
        dataset: &Dataset,
        source_idx: i32,
        source_node: &ArchivedNode,
        item_seed: u64,
        num_walks: usize,
        max_walk_length: usize,
        step_seed: u64,
        cutoff: Option<i64>,
        deadline: Instant,
        p2f_count_cache: &mut HashMap<i32, usize>,
    ) -> HashMap<i32, usize> {
        let mut rng = StdRng::seed_from_u64(
            step_seed
                .wrapping_add(item_seed)
                .wrapping_add(0xD0D0_D0D0_D0D0_D0D0),
        );

        let target_ts: Option<i64> = dataset.node_ts_us(source_idx);
        let bound = temporal_bound_us(target_ts, cutoff);

        let mut similar_node_visits: HashMap<i32, usize> = HashMap::new();
        let mut valid_f2p_buf: Vec<i32> = Vec::with_capacity(self.max_f2p_nbrs);

        for _ in 0..num_walks {
            check_deadline(deadline);
            let mut current_idx = source_idx;

            for _ in 0..max_walk_length {
                let current_node = get_node(dataset, current_idx);

                if current_node.table_name_idx == source_node.table_name_idx
                    && current_idx != source_idx
                    && node_quotable_us(dataset, current_idx, source_idx, bound)
                {
                    *similar_node_visits.entry(current_idx).or_insert(0) += 1;
                }

                let next_idx = match self.select_random_neighbor(
                    dataset,
                    current_idx,
                    current_node,
                    bound,
                    target_ts,
                    &mut rng,
                    p2f_count_cache,
                    &mut valid_f2p_buf,
                ) {
                    Some(idx) => idx,
                    None => break,
                };

                current_idx = next_idx;
            }
        }

        similar_node_visits
    }

    #[allow(clippy::too_many_arguments)]
    fn select_random_neighbor(
        &self,
        dataset: &Dataset,
        current_idx: i32,
        current_node: &ArchivedNode,
        bound: Option<i64>,
        target_ts: Option<i64>,
        rng: &mut StdRng,
        p2f_count_cache: &mut HashMap<i32, usize>,
        valid_f2p_buf: &mut Vec<i32>,
    ) -> Option<i32> {
        let p2f_edges = get_p2f_edges(dataset, current_idx);

        let valid_p2f_count = *p2f_count_cache.entry(current_idx).or_insert_with(|| {
            p2f_edges
                .as_slice()
                .partition_point(|edge| edge_visible_us(dataset, edge, bound, target_ts))
        });

        valid_f2p_buf.clear();
        let f2p_edges = current_node.f2p_edges.as_slice();
        if bound.is_some() || dataset.has_label_times() {
            for edge in f2p_edges {
                if edge_visible_us(dataset, edge, bound, target_ts) {
                    valid_f2p_buf.push(edge.node_idx.into());
                }
            }
        } else {
            for edge in f2p_edges {
                valid_f2p_buf.push(edge.node_idx.into());
            }
        }
        let valid_f2p_count = valid_f2p_buf.len();

        let total_valid_neighbors = valid_f2p_count + valid_p2f_count;
        if total_valid_neighbors == 0 {
            return None;
        }

        let rand_idx = rng.random_range(0..total_valid_neighbors);
        if rand_idx < valid_f2p_count {
            Some(valid_f2p_buf[rand_idx])
        } else {
            Some(p2f_edges[rand_idx - valid_f2p_count].node_idx.into())
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn add_single_cell(
        &self,
        dataset: &Dataset,
        node: &ArchivedNode,
        cell_i: usize,
        target_node_idx: i32,
        target_column: i32,
        target_sem_type: i32,
        rng: &mut StdRng,
        seq_i: &mut usize,
        slices: &mut Slices,
        mask_prob: f64,
        seed_node_idx: i32,
        bfs_depth: i32,
        p2f_stat: Option<&[f32; P2F_STATS_DIM]>,
    ) {
        if cell_i == MISSING_TARGET_CELL {
            slices.node_idxs[*seq_i] = node.node_idx.into();
            assert!(
                node.f2p_nbr_idxs.len() <= self.max_f2p_nbrs,
                "node {} has {} f2p neighbors, exceeding max_f2p_nbrs={}",
                i32::from(node.node_idx),
                node.f2p_nbr_idxs.len(),
                self.max_f2p_nbrs,
            );
            for (j, f2p_nbr_idx) in node.f2p_nbr_idxs.iter().enumerate() {
                slices.f2p_nbr_idxs[*seq_i * self.max_f2p_nbrs + j] = f2p_nbr_idx.into();
            }
            slices.table_name_idxs[*seq_i] = node.table_name_idx.into();
            slices.col_name_idxs[*seq_i] = target_column;
            slices.class_value_idxs[*seq_i] = -1;
            slices.col_name_values[*seq_i * self.d_text..(*seq_i + 1) * self.d_text]
                .copy_from_slice(get_text_emb(dataset, target_column, self.d_text));
            slices.sem_types[*seq_i] = target_sem_type;
            slices.number_values[*seq_i] = bf16::ZERO;
            slices.datetime_values[*seq_i] = bf16::ZERO;
            slices.datetime_values_f32[*seq_i] = 0.0;
            if !slices.p2f_stats.is_empty()
                && let Some(st) = p2f_stat
            {
                slices.p2f_stats[*seq_i * P2F_STATS_DIM..(*seq_i + 1) * P2F_STATS_DIM]
                    .copy_from_slice(st);
            }
            slices.is_targets[*seq_i] = true;
            slices.is_task_nodes[*seq_i] = true;
            slices.is_padding[*seq_i] = false;
            slices.timestamps[*seq_i] = match node.timestamp.as_ref() {
                Some(ts) => (*ts).into(),
                None => i32::MIN,
            };
            slices.timestamps_i64[*seq_i] = match dataset.node_ts_us(node.node_idx.into()) {
                Some(us) => us.div_euclid(1_000_000),
                None => i64::MIN,
            };
            slices.seed_node_idxs[*seq_i] = seed_node_idx;
            slices.bfs_depths[*seq_i] = bfs_depth;
            *seq_i += 1;
            return;
        }

        let value_is_nan = match &node.sem_types[cell_i] {
            ArchivedSemType::Number => f32::from(node.number_values[cell_i]).is_nan(),
            ArchivedSemType::DateTime => f32::from(node.datetime_values[cell_i]).is_nan(),
            ArchivedSemType::Boolean => f32::from(node.boolean_values[cell_i]).is_nan(),
            ArchivedSemType::Text => false,
        };
        if value_is_nan {
            return;
        }

        slices.node_idxs[*seq_i] = node.node_idx.into();

        assert!(
            node.f2p_nbr_idxs.len() <= self.max_f2p_nbrs,
            "node {} has {} f2p neighbors, exceeding max_f2p_nbrs={}",
            i32::from(node.node_idx),
            node.f2p_nbr_idxs.len(),
            self.max_f2p_nbrs,
        );
        for (j, f2p_nbr_idx) in node.f2p_nbr_idxs.iter().enumerate() {
            slices.f2p_nbr_idxs[*seq_i * self.max_f2p_nbrs + j] = f2p_nbr_idx.into();
        }

        slices.table_name_idxs[*seq_i] = node.table_name_idx.into();
        slices.col_name_idxs[*seq_i] = node.col_name_idxs[cell_i].into();
        slices.class_value_idxs[*seq_i] = node.class_value_idx[cell_i].into();
        slices.col_name_values[*seq_i * self.d_text..(*seq_i + 1) * self.d_text].copy_from_slice(
            get_text_emb(dataset, slices.col_name_idxs[*seq_i], self.d_text),
        );

        slices.sem_types[*seq_i] = match node.sem_types[cell_i] {
            ArchivedSemType::Boolean if !self.legacy_boolean => SemType::Number as i32,
            ref sem => sem.clone() as i32,
        };
        slices.number_values[*seq_i] = bf16::from_f32(match node.sem_types[cell_i] {
            ArchivedSemType::Boolean => node.boolean_values[cell_i].into(),
            _ => node.number_values[cell_i].into(),
        });

        let text_idx: i32 = node.text_values[cell_i].into();
        slices.text_values[*seq_i * self.d_text..(*seq_i + 1) * self.d_text]
            .copy_from_slice(get_text_emb(dataset, text_idx, self.d_text));

        let dt_f32: f32 = node.datetime_values[cell_i].into();
        slices.datetime_values[*seq_i] = bf16::from_f32(dt_f32);
        slices.datetime_values_f32[*seq_i] = dt_f32;
        if !slices.p2f_stats.is_empty()
            && let Some(st) = p2f_stat
        {
            slices.p2f_stats[*seq_i * P2F_STATS_DIM..(*seq_i + 1) * P2F_STATS_DIM]
                .copy_from_slice(st);
        }

        slices.is_targets[*seq_i] =
            if node.node_idx == target_node_idx && node.col_name_idxs[cell_i] == target_column {
                true
            } else {
                rng.random::<f64>() < mask_prob
            };

        slices.is_task_nodes[*seq_i] =
            node.is_task_node || (node.col_name_idxs[cell_i] == target_column);
        slices.is_padding[*seq_i] = false;
        slices.timestamps[*seq_i] = match node.timestamp.as_ref() {
            Some(ts) => (*ts).into(),
            None => i32::MIN,
        };
        slices.timestamps_i64[*seq_i] = match dataset.node_ts_us(node.node_idx.into()) {
            Some(us) => us.div_euclid(1_000_000),
            None => i64::MIN,
        };
        slices.seed_node_idxs[*seq_i] = seed_node_idx;
        slices.bfs_depths[*seq_i] = bfs_depth;

        *seq_i += 1;
    }

    #[allow(clippy::too_many_arguments)]
    fn bfs_collect_nodes(
        &self,
        dataset: &Dataset,
        start_idx: i32,
        rng: &mut StdRng,
        cutoff: Option<i64>,
        target_ts: Option<i64>,
        local_ctx_size: usize,
        bfs_width: usize,
        prefer_latest: bool,
        visited_at_depth: &mut HashMap<i32, usize>,
        mut target_p2f_cache: Option<&mut HashMap<i32, usize>>,
        mut node_p2f_stats: Option<&mut HashMap<i32, [f32; P2F_STATS_DIM]>>,
        deadline: Instant,
    ) -> Vec<(i32, usize)> {
        let use_latest = self.p2f_latest && prefer_latest;
        let use_stratify = self.p2f_stratify;
        let use_detail_dfs = self.p2f_detail_dfs;
        let use_degree = self.emit_p2f_stats;

        let mut result: Vec<(i32, usize)> = Vec::with_capacity(128);

        let start_node = get_node(dataset, start_idx);
        let target_bound = temporal_bound_us(target_ts, cutoff);
        let bound = temporal_bound_us(dataset.node_ts_us(start_idx), target_bound);
        let use_cache = bound.is_some() && bound == target_bound;
        let mut num_cells = 0;

        let mut f2p_ftr: Vec<(usize, i32)> = Vec::with_capacity(64);
        let mut frontier = if use_latest {
            let mut h = BinaryHeap::new();
            h.push((
                dataset.node_vis_us(start_idx).unwrap_or(i64::MIN),
                rng.random(),
                start_idx,
            ));
            Frontier::Latest(vec![h])
        } else {
            Frontier::Plain(vec![vec![start_idx]])
        };

        let mut pending_p2f: Vec<Vec<i32>> = Vec::with_capacity(8);

        let expand_node_p2f =
            |node_idx: i32,
             depth: usize,
             f2p_ftr: &mut Vec<(usize, i32)>,
             frontier: &mut Frontier,
             target_p2f_cache: &mut Option<&mut HashMap<i32, usize>>,
             node_p2f_stats: &mut Option<&mut HashMap<i32, [f32; P2F_STATS_DIM]>>,
             rng: &mut StdRng| {
                let full_p2f = get_p2f_edges(dataset, node_idx).as_slice();
                if full_p2f.is_empty() {
                    return;
                }
                let valid_edges = if use_cache
                    && let Some(cache) = target_p2f_cache.as_deref_mut()
                {
                    *cache.entry(node_idx).or_insert_with(|| {
                        full_p2f
                            .partition_point(|edge| edge_visible_us(dataset, edge, bound, target_ts))
                    })
                } else if bound.is_some() {
                    full_p2f
                        .partition_point(|edge| edge_visible_us(dataset, edge, bound, target_ts))
                } else {
                    full_p2f
                        .partition_point(|edge| dataset.node_vis_us(edge.node_idx.into()).is_none())
                };

                let p2f_edges = &full_p2f[..valid_edges];
                if p2f_edges.is_empty() {
                    return;
                }

                let eligible = |edge: &ArchivedEdge| {
                    edge.table_type == ArchivedTableType::Db
                        || edge.table_name_idx == start_node.table_name_idx
                };

                if use_stratify || use_detail_dfs || use_degree {
                    let cached_tb = if let Some(hit) = dataset.p2f_table_cache.get(&node_idx) {
                        Some(Arc::clone(&hit))
                    } else if full_p2f.len() > 256
                        && (full_p2f.len() <= BUCKET_EXACT_MAX_LEN
                            || (full_p2f.len() > MEGA_HUB_MIN_LEN && dataset.mmap_populated))
                        && dataset.p2f_table_cache_elems.load(Ordering::Relaxed)
                            < P2F_CACHE_MAX_ELEMS
                    {
                        Some(get_or_build_buckets(dataset, node_idx, full_p2f))
                    } else {
                        None
                    };
                    let is_large_approx = match cached_tb {
                        Some(ref tb) => !tb.exact,
                        None => valid_edges > BUCKET_EXACT_MAX_LEN,
                    };
                    let inline_tb;
                    let buckets_ref: &[(i32, bool, Vec<u32>)] = if let Some(ref arc_tb) = cached_tb
                    {
                        &arc_tb.buckets
                    } else if !is_large_approx {
                        inline_tb = build_inline_buckets(p2f_edges);
                        &inline_tb
                    } else if use_stratify {
                        inline_tb = build_large_p2f_buckets(
                            p2f_edges,
                            i32::from(start_node.table_name_idx),
                            dataset.mmap_populated,
                            use_latest,
                            rng,
                        );
                        &inline_tb
                    } else {
                        inline_tb = Vec::new();
                        &inline_tb
                    };

                    if use_degree
                        && let Some(stats_map) = node_p2f_stats.as_deref_mut()
                        && !stats_map.contains_key(&node_idx)
                    {
                        let skey = (node_idx, bound.unwrap_or(i64::MIN));
                        let st = if let Some(hit) = dataset.p2f_stats_cache.get(&skey) {
                            *hit
                        } else {
                            let computed = if is_large_approx {
                                compute_p2f_stats_fast(dataset, p2f_edges, bound)
                            } else {
                                compute_p2f_stats(dataset, p2f_edges, buckets_ref, valid_edges, bound)
                            };
                            if dataset.p2f_stats_cache.len() < 524_288 {
                                dataset.p2f_stats_cache.insert(skey, computed);
                            }
                            computed
                        };
                        stats_map.insert(node_idx, st);
                    }

                    if use_stratify || (use_detail_dfs && !is_large_approx) {
                        let mut detail_excluded_tables: Vec<i32> = Vec::new();
                        let mut active_buckets: Vec<(i32, &[u32])> = Vec::new();
                        for (t_idx, is_db, idxs) in buckets_ref.iter() {
                            if !*is_db && *t_idx != i32::from(start_node.table_name_idx) {
                                continue;
                            }
                            let vcnt = if cached_tb.is_some() {
                                idxs.partition_point(|&ei| (ei as usize) < valid_edges)
                            } else {
                                idxs.len()
                            };
                            if vcnt == 0 {
                                continue;
                            }
                            if use_detail_dfs
                                && !is_large_approx
                                && *is_db
                                && vcnt == 1
                                && depth < 4
                            {
                                let child_idx: i32 = p2f_edges[idxs[0] as usize].node_idx.into();
                                f2p_ftr.push((depth + 1, child_idx));
                                detail_excluded_tables.push(*t_idx);
                            } else {
                                active_buckets.push((*t_idx, &idxs[..vcnt]));
                            }
                        }

                        if use_stratify {
                            let k = active_buckets.len();
                            if k > 0 {
                                let mut order: Vec<usize> = (0..k).collect();
                                order.sort_by_key(|&i| active_buckets[i].1.len());
                                let mut quotas = vec![0usize; k];
                                let mut rem_budget = bfs_width;
                                for (pos, &bi) in order.iter().enumerate() {
                                    let rem_k = k - pos;
                                    let share = rem_budget / rem_k;
                                    let extra = usize::from(pos < (rem_budget % rem_k));
                                    let want = (share + extra).min(active_buckets[bi].1.len());
                                    quotas[bi] = want;
                                    rem_budget = rem_budget.saturating_sub(want);
                                }
                                let mut all_picked: Vec<i32> = Vec::with_capacity(bfs_width);
                                for (bi, &(_t_idx, b_idxs)) in active_buckets.iter().enumerate() {
                                    let q = quotas[bi];
                                    if q == 0 {
                                        continue;
                                    }
                                    for (nidx, _) in sample_from_bucket(
                                        dataset,
                                        p2f_edges,
                                        b_idxs,
                                        q,
                                        use_latest,
                                        rng,
                                    ) {
                                        all_picked.push(nidx);
                                    }
                                }
                                push_flat_frontier(frontier, depth + 1, &all_picked, dataset, rng);
                            }
                            return;
                        } else if !detail_excluded_tables.is_empty() {
                            let eligible_nd = |edge: &ArchivedEdge| {
                                if !eligible(edge) {
                                    return false;
                                }
                                if edge.table_type == ArchivedTableType::Db
                                    && detail_excluded_tables
                                        .contains(&i32::from(edge.table_name_idx))
                                {
                                    return false;
                                }
                                true
                            };
                            let chosen = sample_flat_p2f(
                                dataset,
                                p2f_edges,
                                bfs_width,
                                use_latest,
                                &eligible_nd,
                                rng,
                                deadline,
                            );
                            push_flat_frontier(frontier, depth + 1, &chosen, dataset, rng);
                            return;
                        }
                    }
                }

                let chosen = sample_flat_p2f(
                    dataset,
                    p2f_edges,
                    bfs_width,
                    use_latest,
                    &eligible,
                    rng,
                    deadline,
                );
                push_flat_frontier(frontier, depth + 1, &chosen, dataset, rng);
            };

        loop {
            check_deadline(deadline);

            let (depth, node_idx) = if !f2p_ftr.is_empty() {
                f2p_ftr.pop().unwrap()
            } else {
                let d_f = match &frontier {
                    Frontier::Plain(v) => v.iter().position(|d| !d.is_empty()),
                    Frontier::Latest(v) => v.iter().position(|h| !h.is_empty()),
                };
                let d_p = pending_p2f.iter().position(|v| !v.is_empty());
                if let Some(dp) = d_p
                    && d_f.is_none_or(|df| dp + 1 <= df)
                {
                    let hubs = std::mem::take(&mut pending_p2f[dp]);
                    for hub_idx in hubs {
                        check_deadline(deadline);
                        expand_node_p2f(
                            hub_idx,
                            dp,
                            &mut f2p_ftr,
                            &mut frontier,
                            &mut target_p2f_cache,
                            &mut node_p2f_stats,
                            rng,
                        );
                    }
                    continue;
                }
                match &mut frontier {
                    Frontier::Plain(v) => match d_f {
                        None => return result,
                        Some(depth) => {
                            let l = v[depth].len();
                            let r = rng.random_range(0..l);
                            v[depth].swap(r, l - 1);
                            (depth, v[depth].pop().unwrap())
                        }
                    },
                    Frontier::Latest(v) => match d_f {
                        None => return result,
                        Some(depth) => (depth, v[depth].pop().unwrap().2),
                    },
                }
            };

            if let Some(&prev_depth) = visited_at_depth.get(&node_idx)
                && prev_depth <= depth
            {
                continue;
            }

            let node = get_node(dataset, node_idx);

            num_cells += node.col_name_idxs.len();
            if num_cells >= local_ctx_size {
                return result;
            }

            visited_at_depth.insert(node_idx, depth);

            result.push((node_idx, depth));

            for edge in node.f2p_edges.iter() {
                if !edge_visible_us(dataset, edge, bound, target_ts) {
                    continue;
                }
                f2p_ftr.push((depth + 1, edge.node_idx.into()));
            }

            let full_p2f = get_p2f_edges(dataset, node_idx).as_slice();
            if full_p2f.is_empty() {
                continue;
            }

            if use_degree
                && full_p2f.len() > 64
                && let Some(stats_map) = node_p2f_stats.as_deref_mut()
                && !stats_map.contains_key(&node_idx)
            {
                let skey = (node_idx, bound.unwrap_or(i64::MIN));
                if let Some(hit) = dataset.p2f_stats_cache.get(&skey) {
                    stats_map.insert(node_idx, *hit);
                } else {
                    let valid_edges = if use_cache
                        && let Some(cache) = target_p2f_cache.as_deref_mut()
                    {
                        *cache.entry(node_idx).or_insert_with(|| {
                            full_p2f.partition_point(|edge| {
                                edge_visible_us(dataset, edge, bound, target_ts)
                            })
                        })
                    } else if bound.is_some() {
                        full_p2f.partition_point(|edge| {
                            edge_visible_us(dataset, edge, bound, target_ts)
                        })
                    } else {
                        full_p2f.partition_point(|edge| {
                            dataset.node_vis_us(edge.node_idx.into()).is_none()
                        })
                    };
                    if valid_edges > 0 {
                        let exact_tb = dataset
                            .p2f_table_cache
                            .get(&node_idx)
                            .and_then(|hit| hit.exact.then(|| Arc::clone(&hit)));
                        let st = if let Some(ref tb) = exact_tb {
                            compute_p2f_stats(
                                dataset,
                                &full_p2f[..valid_edges],
                                &tb.buckets,
                                valid_edges,
                                bound,
                            )
                        } else {
                            compute_p2f_stats_fast(dataset, &full_p2f[..valid_edges], bound)
                        };
                        if dataset.p2f_stats_cache.len() < 524_288 {
                            dataset.p2f_stats_cache.insert(skey, st);
                        }
                        stats_map.insert(node_idx, st);
                    }
                }
            }

            if full_p2f.len() <= 64 {
                expand_node_p2f(
                    node_idx,
                    depth,
                    &mut f2p_ftr,
                    &mut frontier,
                    &mut target_p2f_cache,
                    &mut node_p2f_stats,
                    rng,
                );
            } else {
                while pending_p2f.len() <= depth {
                    pending_p2f.push(Vec::new());
                }
                pending_p2f[depth].push(node_idx);
            }
        }
    }
}

fn build_inline_buckets(edges: &[ArchivedEdge]) -> Vec<(i32, bool, Vec<u32>)> {
    let mut buckets: Vec<(i32, bool, Vec<u32>)> = Vec::with_capacity(4);
    for (i, e) in edges.iter().enumerate() {
        let t = i32::from(e.table_name_idx);
        let d = e.table_type == ArchivedTableType::Db;
        if let Some((_, _, v)) = buckets.iter_mut().find(|(bt, bd, _)| *bt == t && *bd == d) {
            v.push(i as u32);
        } else {
            let mut v = Vec::with_capacity(32);
            v.push(i as u32);
            buckets.push((t, d, v));
        }
    }
    buckets.sort_by_key(|(t, d, _)| (*t, *d));
    buckets
}

fn build_large_p2f_buckets(
    edges: &[ArchivedEdge],
    start_table_idx: i32,
    mmap_populated: bool,
    use_latest: bool,
    rng: &mut StdRng,
) -> Vec<(i32, bool, Vec<u32>)> {
    let tail_scan: usize = if mmap_populated { 4_096 } else { 1_024 };
    let log_probes: usize = if mmap_populated { 1_024 } else { 256 };
    let unif_probes: usize = if mmap_populated { 4_096 } else { 512 };

    let n = edges.len();
    let mut buckets: Vec<(i32, bool, Vec<u32>)> = Vec::with_capacity(4);
    let mut push_idx = |i: usize| {
        let e = &edges[i];
        let d = e.table_type == ArchivedTableType::Db;
        let t = i32::from(e.table_name_idx);
        if !d && t != start_table_idx {
            return;
        }
        if let Some((_, _, v)) = buckets.iter_mut().find(|(bt, bd, _)| *bt == t && *bd == d) {
            v.push(i as u32);
        } else {
            let mut v = Vec::with_capacity(64);
            v.push(i as u32);
            buckets.push((t, d, v));
        }
    };

    if use_latest {
        let tail_start = n.saturating_sub(tail_scan);
        if tail_start > 0 {
            let mut probe_idxs: Vec<usize> = Vec::with_capacity(log_probes);
            let max_off = tail_start as f64;
            for _ in 0..log_probes {
                let u: f64 = rng.random();
                let off = (max_off.powf(u) - 1.0).clamp(0.0, max_off - 1.0) as usize;
                probe_idxs.push(tail_start - 1 - off);
            }
            probe_idxs.sort_unstable();
            probe_idxs.dedup();
            for i in probe_idxs {
                push_idx(i);
            }
        }
        for i in tail_start..n {
            push_idx(i);
        }
    } else {
        let mut idxs: Vec<usize> = index::sample(rng, n, unif_probes.min(n)).into_vec();
        idxs.sort_unstable();
        for i in idxs {
            push_idx(i);
        }
    }
    buckets.sort_by_key(|(t, d, _)| (*t, *d));
    buckets
}

fn compute_p2f_stats_fast(
    dataset: &Dataset,
    p2f_edges: &[ArchivedEdge],
    bound: Option<i64>,
) -> [f32; P2F_STATS_DIM] {
    const WINDOWS_US: [i64; 5] = [
        3_600_000_000,
        86_400_000_000,
        7 * 86_400_000_000,
        30 * 86_400_000_000,
        365 * 86_400_000_000,
    ];
    let n = p2f_edges.len();
    if n == 0 {
        return [0.0; P2F_STATS_DIM];
    }
    let db_frac = |lo: usize, hi: usize| -> f64 {
        let len = hi.saturating_sub(lo);
        if len == 0 {
            return 0.0;
        }
        let probes = len.min(32);
        let step = (len / probes).max(1);
        let mut db_hits = 0usize;
        let mut total = 0usize;
        let mut pos = lo;
        while pos < hi && total < probes {
            if p2f_edges[pos].table_type == ArchivedTableType::Db {
                db_hits += 1;
            }
            total += 1;
            pos += step;
        }
        (db_hits as f64) / (total.max(1) as f64)
    };

    let total_db = ((n as f64) * db_frac(0, n)).round() as f32;

    let mut latest_ts: Option<i64> = None;
    let scan_lo = n.saturating_sub(4_096);
    for i in (scan_lo..n).rev() {
        if p2f_edges[i].table_type == ArchivedTableType::Db {
            latest_ts = dataset.node_vis_us(p2f_edges[i].node_idx.into());
            if latest_ts.is_some() {
                break;
            }
        }
    }

    let mut w_counts: [f32; 5] = [0.0; 5];
    if let Some(b) = bound
        && latest_ts.is_some()
    {
        for (wi, &w) in WINDOWS_US.iter().enumerate() {
            let lo_ts = Some(b.saturating_sub(w));
            let pos = p2f_edges.partition_point(|e| dataset.node_vis_us(e.node_idx.into()) < lo_ts);
            let cnt = n - pos;
            if cnt > 0 {
                w_counts[wi] = ((cnt as f64) * db_frac(pos, n)) as f32;
            }
        }
    }

    let (has_latest, age_h) = match (bound, latest_ts) {
        (Some(b), Some(lt)) => {
            let age_us = (b - lt).max(0) as f64;
            (1.0f32, ((age_us / 3_600_000_000.0).ln_1p()) as f32)
        }
        _ => (0.0f32, 0.0f32),
    };
    [
        total_db.ln_1p(),
        w_counts[0].ln_1p(),
        w_counts[1].ln_1p(),
        w_counts[2].ln_1p(),
        w_counts[3].ln_1p(),
        w_counts[4].ln_1p(),
        has_latest,
        age_h,
    ]
}

fn build_capped_buckets(
    edges: &[ArchivedEdge],
    max_per_bucket: usize,
    exact_tail: usize,
) -> Vec<(i32, bool, Vec<u32>)> {
    let mut counts: Vec<(i32, bool, usize)> = Vec::with_capacity(4);
    for e in edges.iter() {
        let t = i32::from(e.table_name_idx);
        let d = e.table_type == ArchivedTableType::Db;
        if let Some((_, _, c)) = counts.iter_mut().find(|(bt, bd, _)| *bt == t && *bd == d) {
            *c += 1;
        } else {
            counts.push((t, d, 1));
        }
    }
    counts.sort_by_key(|(t, d, _)| (*t, *d));
    let n_b = counts.len();
    let mut buckets: Vec<(i32, bool, Vec<u32>)> = counts
        .iter()
        .map(|&(t, d, c)| (t, d, Vec::with_capacity(c.min(max_per_bucket))))
        .collect();
    let mut seen = vec![0usize; n_b];
    let mut next_keep = vec![0usize; n_b];
    let prefix_cap = max_per_bucket.saturating_sub(exact_tail).max(1);
    for (i, e) in edges.iter().enumerate() {
        let t = i32::from(e.table_name_idx);
        let d = e.table_type == ArchivedTableType::Db;
        let bi = counts
            .iter()
            .position(|&(bt, bd, _)| bt == t && bd == d)
            .unwrap();
        let total = counts[bi].2;
        let k = seen[bi];
        seen[bi] = k + 1;
        if total <= max_per_bucket {
            buckets[bi].2.push(i as u32);
        } else {
            let tail_start = total - exact_tail;
            if k >= tail_start {
                buckets[bi].2.push(i as u32);
            } else if k == next_keep[bi] {
                buckets[bi].2.push(i as u32);
                let pushed = buckets[bi].2.len();
                next_keep[bi] = (pushed * tail_start) / prefix_cap;
            }
        }
    }
    buckets
}

fn get_or_build_buckets(
    dataset: &Dataset,
    node_idx: i32,
    full_edges: &[ArchivedEdge],
) -> Arc<TableBuckets> {
    if let Some(hit) = dataset.p2f_table_cache.get(&node_idx) {
        return Arc::clone(&hit);
    }
    let exact = full_edges.len() <= BUCKET_EXACT_MAX_LEN;
    let buckets = if exact {
        build_inline_buckets(full_edges)
    } else {
        build_capped_buckets(full_edges, 32_768, 8_192)
    };
    let stored: usize = buckets.iter().map(|(_, _, v)| v.len()).sum();
    let tb = Arc::new(TableBuckets { buckets, exact });
    if dataset.p2f_table_cache.len() < 131_072
        && dataset.p2f_table_cache_elems.load(Ordering::Relaxed) + stored <= P2F_CACHE_MAX_ELEMS
        && dataset
            .p2f_table_cache
            .insert(node_idx, Arc::clone(&tb))
            .is_none()
    {
        dataset
            .p2f_table_cache_elems
            .fetch_add(stored, Ordering::Relaxed);
    }
    tb
}

fn compute_p2f_stats(
    dataset: &Dataset,
    p2f_edges: &[ArchivedEdge],
    buckets: &[(i32, bool, Vec<u32>)],
    valid_edges: usize,
    bound: Option<i64>,
) -> [f32; P2F_STATS_DIM] {
    const WINDOWS_US: [i64; 5] = [
        3_600_000_000,
        86_400_000_000,
        7 * 86_400_000_000,
        30 * 86_400_000_000,
        365 * 86_400_000_000,
    ];
    let mut total_db: usize = 0;
    let mut w_counts: [usize; 5] = [0; 5];
    let mut latest_ts: Option<i64> = None;

    for (_, is_db, idxs) in buckets.iter() {
        if !*is_db {
            continue;
        }
        let vcnt = idxs.partition_point(|&ei| (ei as usize) < valid_edges);
        if vcnt == 0 {
            continue;
        }
        let slice = &idxs[..vcnt];
        total_db += vcnt;
        let last_vis = dataset.node_vis_us(p2f_edges[slice[vcnt - 1] as usize].node_idx.into());
        if let Some(lt) = last_vis {
            latest_ts = Some(match latest_ts {
                Some(prev) => prev.max(lt),
                None => lt,
            });
        }
        if let Some(b) = bound
            && last_vis.is_some()
        {
            for (wi, &w) in WINDOWS_US.iter().enumerate() {
                let lo_ts = Some(b.saturating_sub(w));
                let pos = slice.partition_point(|&ei| {
                    dataset.node_vis_us(p2f_edges[ei as usize].node_idx.into()) < lo_ts
                });
                w_counts[wi] += vcnt - pos;
            }
        }
    }

    let (has_latest, age_h) = match (bound, latest_ts) {
        (Some(b), Some(lt)) => {
            let age_us = (b - lt).max(0) as f64;
            (1.0f32, ((age_us / 3_600_000_000.0).ln_1p()) as f32)
        }
        _ => (0.0f32, 0.0f32),
    };
    [
        (total_db as f32).ln_1p(),
        (w_counts[0] as f32).ln_1p(),
        (w_counts[1] as f32).ln_1p(),
        (w_counts[2] as f32).ln_1p(),
        (w_counts[3] as f32).ln_1p(),
        (w_counts[4] as f32).ln_1p(),
        has_latest,
        age_h,
    ]
}

fn sample_from_bucket(
    dataset: &Dataset,
    p2f_edges: &[ArchivedEdge],
    b_idxs: &[u32],
    quota: usize,
    use_latest: bool,
    rng: &mut StdRng,
) -> Vec<(i32, Option<i64>)> {
    let n = b_idxs.len();
    if n <= quota {
        return b_idxs
            .iter()
            .map(|&ei| {
                let nidx: i32 = p2f_edges[ei as usize].node_idx.into();
                (nidx, dataset.node_vis_us(nidx))
            })
            .collect();
    }
    if !use_latest {
        return index::sample(rng, n, quota)
            .iter()
            .map(|pos| {
                let nidx: i32 = p2f_edges[b_idxs[pos] as usize].node_idx.into();
                (nidx, None)
            })
            .collect();
    }
    let n_untimed = b_idxs.partition_point(|&ei| {
        dataset
            .node_vis_us(p2f_edges[ei as usize].node_idx.into())
            .is_none()
    });
    let timed = &b_idxs[n_untimed..];
    let mut out = Vec::with_capacity(quota);
    if timed.len() >= quota {
        let log_recency = timed.len() > quota * 2;
        let q_latest = if log_recency {
            (quota * 2).div_ceil(3)
        } else {
            quota
        };
        let q_hist = quota - q_latest;
        let t_cut = dataset
            .node_vis_us(p2f_edges[timed[timed.len() - q_latest] as usize].node_idx.into());
        let lo = timed.partition_point(|&ei| {
            dataset.node_vis_us(p2f_edges[ei as usize].node_idx.into()) < t_cut
        });
        let hi = timed.partition_point(|&ei| {
            dataset.node_vis_us(p2f_edges[ei as usize].node_idx.into()) <= t_cut
        });
        for &ei in &timed[hi..] {
            let nidx: i32 = p2f_edges[ei as usize].node_idx.into();
            out.push((nidx, dataset.node_vis_us(nidx)));
        }
        let need = q_latest.saturating_sub(out.len());
        let tie_slice = &timed[lo..hi];
        if need > 0 && !tie_slice.is_empty() {
            if tie_slice.len() <= need {
                for &ei in tie_slice {
                    let nidx: i32 = p2f_edges[ei as usize].node_idx.into();
                    out.push((nidx, t_cut));
                }
            } else {
                for pos in index::sample(rng, tie_slice.len(), need).iter() {
                    let nidx: i32 = p2f_edges[tie_slice[pos] as usize].node_idx.into();
                    out.push((nidx, t_cut));
                }
            }
        }
        if q_hist > 0 && lo > 0 {
            let mut seen_pos: HashSet<usize> = HashSet::with_capacity(q_hist);
            let max_off = lo as f64;
            for _ in 0..(q_hist * 3) {
                if seen_pos.len() == q_hist {
                    break;
                }
                let u: f64 = rng.random();
                let off = (max_off.powf(u) - 1.0).clamp(0.0, max_off - 1.0) as usize;
                let pos = lo - 1 - off;
                if seen_pos.insert(pos) {
                    let nidx: i32 = p2f_edges[timed[pos] as usize].node_idx.into();
                    out.push((nidx, dataset.node_vis_us(nidx)));
                }
            }
        }
    } else {
        for &ei in timed {
            let nidx: i32 = p2f_edges[ei as usize].node_idx.into();
            out.push((nidx, dataset.node_vis_us(nidx)));
        }
        let need = quota - out.len();
        let untimed = &b_idxs[..n_untimed];
        for pos in index::sample(rng, untimed.len(), need.min(untimed.len())).iter() {
            let nidx: i32 = p2f_edges[untimed[pos] as usize].node_idx.into();
            out.push((nidx, None));
        }
    }
    out
}

fn sample_flat_p2f<F: Fn(&ArchivedEdge) -> bool>(
    dataset: &Dataset,
    p2f_edges: &[ArchivedEdge],
    bfs_width: usize,
    use_latest: bool,
    eligible: &F,
    rng: &mut StdRng,
    deadline: Instant,
) -> Vec<i32> {
    let n = p2f_edges.len();
    let mut chosen: Vec<i32> = Vec::with_capacity(bfs_width.min(n));
    if n <= bfs_width {
        chosen.extend(
            p2f_edges
                .iter()
                .filter(|e| eligible(e))
                .map(|e| i32::from(e.node_idx)),
        );
        return chosen;
    }
    if !use_latest {
        let budget = (DRAW_BUDGET * bfs_width).min(n);
        let mut swapped: HashMap<usize, usize> = HashMap::with_capacity(budget);
        for j in 0..budget {
            if chosen.len() == bfs_width {
                break;
            }
            if j & (DEADLINE_CHECK_EVERY - 1) == 0 {
                check_deadline(deadline);
            }
            let r = rng.random_range(j..n);
            let pick = *swapped.get(&r).unwrap_or(&r);
            let at_j = *swapped.get(&j).unwrap_or(&j);
            swapped.insert(r, at_j);
            if eligible(&p2f_edges[pick]) {
                chosen.push(p2f_edges[pick].node_idx.into());
            }
        }
        return chosen;
    }

    let n_untimed =
        p2f_edges.partition_point(|e| dataset.node_vis_us(e.node_idx.into()).is_none());
    let timed = &p2f_edges[n_untimed..];
    let mut end = timed.len();
    let mut skipped_inelig = 0usize;
    let max_skip = (16 * bfs_width).max(4096);
    while end > 0 && chosen.len() < bfs_width && skipped_inelig < max_skip {
        check_deadline(deadline);
        let t_grp = dataset.node_vis_us(timed[end - 1].node_idx.into());
        let lo = timed[..end].partition_point(|e| dataset.node_vis_us(e.node_idx.into()) < t_grp);
        let grp = &timed[lo..end];
        let need = bfs_width - chosen.len();
        if grp.len() <= need {
            for e in grp {
                if eligible(e) {
                    chosen.push(e.node_idx.into());
                } else {
                    skipped_inelig += 1;
                }
            }
        } else {
            let budget = (DRAW_BUDGET * need).min(grp.len());
            let mut swapped: HashMap<usize, usize> = HashMap::with_capacity(budget);
            for j in 0..budget {
                if chosen.len() == bfs_width {
                    break;
                }
                if j & (DEADLINE_CHECK_EVERY - 1) == 0 {
                    check_deadline(deadline);
                }
                let r = rng.random_range(j..grp.len());
                let pick = *swapped.get(&r).unwrap_or(&r);
                let at_j = *swapped.get(&j).unwrap_or(&j);
                swapped.insert(r, at_j);
                if eligible(&grp[pick]) {
                    chosen.push(grp[pick].node_idx.into());
                } else {
                    skipped_inelig += 1;
                }
            }
        }
        end = lo;
    }
    if chosen.len() < bfs_width && n_untimed > 0 {
        let untimed = &p2f_edges[..n_untimed];
        let need = bfs_width - chosen.len();
        let budget = (DRAW_BUDGET * need).min(untimed.len());
        let mut swapped: HashMap<usize, usize> = HashMap::with_capacity(budget);
        for j in 0..budget {
            if chosen.len() == bfs_width {
                break;
            }
            let r = rng.random_range(j..untimed.len());
            let pick = *swapped.get(&r).unwrap_or(&r);
            let at_j = *swapped.get(&j).unwrap_or(&j);
            swapped.insert(r, at_j);
            if eligible(&untimed[pick]) {
                chosen.push(untimed[pick].node_idx.into());
            }
        }
    }
    chosen
}

fn push_flat_frontier(
    frontier: &mut Frontier,
    next_depth: usize,
    chosen: &[i32],
    dataset: &Dataset,
    rng: &mut StdRng,
) {
    match frontier {
        Frontier::Plain(v) => {
            while v.len() <= next_depth {
                v.push(Vec::new());
            }
            v[next_depth].extend_from_slice(chosen);
        }
        Frontier::Latest(v) => {
            while v.len() <= next_depth {
                v.push(BinaryHeap::new());
            }
            for &nidx in chosen {
                v[next_depth].push((
                    dataset.node_vis_us(nidx).unwrap_or(i64::MIN),
                    rng.random(),
                    nidx,
                ));
            }
        }
    }
}

enum Frontier {
    Plain(Vec<Vec<i32>>),
    Latest(Vec<BinaryHeap<(i64, u64, i32)>>),
}

#[allow(clippy::too_many_arguments)]
fn extend_with_seed_bfs(
    sampler: &Sampler,
    dataset: &Dataset,
    seed_node_idx: i32,
    target_node_idx: i32,
    target_node: &ArchivedNode,
    target_column: i32,
    columns_to_drop: &[i32],
    cutoff: Option<i64>,
    local_ctx_size: usize,
    bfs_width: usize,
    prefer_latest: bool,
    ctx_len: usize,
    bfs_rng: &mut StdRng,
    visited_at_depth: &mut HashMap<i32, usize>,
    visited_in_ctx: &mut HashSet<i32>,
    cells_to_add: &mut Vec<(i32, usize, i32, i32, i32)>,
    target_p2f_cache: Option<&mut HashMap<i32, usize>>,
    node_p2f_stats: Option<&mut HashMap<i32, [f32; P2F_STATS_DIM]>>,
    deadline: Instant,
) -> bool {
    let target_ts = dataset.node_ts_us(target_node_idx);
    let target_bound = temporal_bound_us(target_ts, cutoff);
    let bfs_nodes = sampler.bfs_collect_nodes(
        dataset,
        seed_node_idx,
        bfs_rng,
        cutoff,
        target_ts,
        local_ctx_size,
        bfs_width,
        prefer_latest,
        visited_at_depth,
        target_p2f_cache,
        node_p2f_stats,
        deadline,
    );

    for (bfs_node_idx, depth) in bfs_nodes {
        check_deadline(deadline);
        if visited_in_ctx.contains(&bfs_node_idx) {
            continue;
        }
        visited_in_ctx.insert(bfs_node_idx);

        let node = get_node(dataset, bfs_node_idx);

        if bfs_node_idx != target_node_idx
            && node.is_task_node
            && (!node_quotable_us(dataset, bfs_node_idx, target_node_idx, target_bound)
                || seed_label_missing(node, target_column))
        {
            continue;
        }

        for cell_i in 0..node.col_name_idxs.len() {
            if cell_i & (DEADLINE_CHECK_EVERY - 1) == 0 {
                check_deadline(deadline);
            }
            let col_idx: i32 = node.col_name_idxs[cell_i].into();

            if columns_to_drop.contains(&col_idx)
                && (node.node_idx == target_node_idx
                    || (target_node.timestamp.is_some() && node.timestamp == target_node.timestamp))
            {
                continue;
            }

            if bfs_node_idx == target_node_idx && col_idx == target_column {
                continue;
            }

            cells_to_add.push((bfs_node_idx, cell_i, col_idx, seed_node_idx, depth as i32));

            if cells_to_add.len() == ctx_len {
                return true;
            }
        }
    }
    false
}

#[cfg(feature = "vecdb")]
struct VectorDbStream<'a> {
    entry: &'a VectorDbEntry,
    target_node_idx: i32,
    target_ts: Option<i64>,
    query: &'a [f32],

    buffer: Vec<i32>,
    cursor: usize,

    last_k: usize,

    yielded: HashSet<i32>,
    exhausted: bool,
}

#[cfg(feature = "vecdb")]
const VDB_INIT_K: usize = 64;

#[cfg(feature = "vecdb")]
impl<'a> VectorDbStream<'a> {
    fn new(
        entry: &'a VectorDbEntry,
        dataset: &Dataset,
        target_node_idx: i32,
        cutoff: Option<i64>,
    ) -> Self {
        let local_offset = target_node_idx - entry.node_idx_offset;
        assert!(
            local_offset >= 0 && (local_offset as usize) < entry.num_rows,
            "target node {} is outside the FAISS-indexed range [{}, {})",
            target_node_idx,
            entry.node_idx_offset,
            entry.node_idx_offset + entry.num_rows as i32,
        );
        let local_idx = local_offset as usize;
        let (pref, vectors, suf) = unsafe { entry.vectors_mmap.align_to::<f32>() };
        assert!(
            pref.is_empty() && suf.is_empty(),
            "FAISS vectors mmap is not f32-aligned"
        );
        let query = &vectors[local_idx * entry.dim..(local_idx + 1) * entry.dim];
        let target_ts = temporal_bound_us(dataset.node_ts_us(target_node_idx), cutoff);
        Self {
            entry,
            target_node_idx,
            target_ts,
            query,
            buffer: Vec::new(),
            cursor: 0,
            last_k: 0,
            yielded: HashSet::new(),
            exhausted: false,
        }
    }

    fn next(&mut self, dataset: &Dataset) -> Option<i32> {
        loop {
            if self.cursor < self.buffer.len() {
                let v = self.buffer[self.cursor];
                self.cursor += 1;
                return Some(v);
            }
            if self.exhausted {
                return None;
            }
            self.expand(dataset);
        }
    }

    fn expand(&mut self, dataset: &Dataset) {
        let new_k = if self.last_k == 0 {
            VDB_INIT_K.min(self.entry.num_rows)
        } else {
            (self.last_k * 2).min(self.entry.num_rows)
        };
        if new_k == self.last_k {
            self.exhausted = true;
            return;
        }
        let result = self
            .entry
            .index
            .lock()
            .unwrap()
            .search(self.query, new_k)
            .unwrap_or_else(|e| panic!("FAISS search failed (k={}): {}", new_k, e));
        for &label in result.labels.iter() {
            if label.is_none() {
                continue;
            }
            let local = label.to_native();
            if local < 0 || (local as usize) >= self.entry.num_rows {
                continue;
            }
            let global_idx = self.entry.node_idx_offset + local as i32;
            if global_idx == self.target_node_idx {
                continue;
            }

            if !self.yielded.insert(global_idx) {
                continue;
            }

            if !node_quotable_us(dataset, global_idx, self.target_node_idx, self.target_ts) {
                continue;
            }
            self.buffer.push(global_idx);
        }
        self.last_k = new_k;
        if new_k >= self.entry.num_rows {
            self.exhausted = true;
        }
    }
}

const PREFER_LATEST_OVERSAMPLE: usize = 4;

fn temporal_bound_us(target_ts: Option<i64>, cutoff: Option<i64>) -> Option<i64> {
    match (target_ts, cutoff) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, None) => a,
        (None, b) => b,
    }
}

fn edge_visible_us(
    dataset: &Dataset,
    edge: &ArchivedEdge,
    bound: Option<i64>,
    target_ts: Option<i64>,
) -> bool {
    if edge.table_type == ArchivedTableType::Db
        && let (Some(b), Some(ts)) = (bound, edge.timestamp.as_ref())
    {
        let ts_sec = i32::from(*ts) as i64;
        if ts_sec > i32::MIN as i64 && ts_sec < i32::MAX as i64 {
            let b_sec = b.div_euclid(1_000_000);
            if ts_sec < b_sec {
                return true;
            }
            if ts_sec > b_sec {
                return false;
            }
        }
    }
    let idx: i32 = edge.node_idx.into();
    let vis = dataset.node_vis_us(idx);
    if vis == Some(i64::MAX) {
        return false;
    }
    let past = match (vis, bound) {
        (Some(t), Some(b)) => t > b,
        _ => false,
    };
    if past {
        return false;
    }
    if edge.table_type != ArchivedTableType::Db
        && !dataset.table_has_explicit_label_time(edge.table_name_idx.into())
    {
        let same_horizon = match (vis, target_ts) {
            (Some(t), Some(tt)) => t == tt,
            _ => false,
        };
        if same_horizon {
            return false;
        }
    }
    true
}

fn node_quotable_us(
    dataset: &Dataset,
    node_idx: i32,
    target_idx: i32,
    bound: Option<i64>,
) -> bool {
    let vis = dataset.node_vis_us(node_idx);
    if vis == Some(i64::MAX) {
        return false;
    }
    let past = match (vis, bound) {
        (Some(t), Some(b)) => t > b,
        _ => false,
    };
    if past {
        return false;
    }
    let node = get_node(dataset, node_idx);
    if node.is_task_node && !dataset.table_has_explicit_label_time(node.table_name_idx.into()) {
        let target_ts = dataset.node_ts_us(target_idx);
        if target_ts.is_some() && vis == target_ts {
            return false;
        }
    }
    true
}

fn seed_label_missing(node: &ArchivedNode, target_column: i32) -> bool {
    let cell_i = match node
        .col_name_idxs
        .iter()
        .position(|&c| i32::from(c) == target_column)
    {
        Some(i) => i,
        None => return true,
    };
    match &node.sem_types[cell_i] {
        ArchivedSemType::Number => f32::from(node.number_values[cell_i]).is_nan(),
        ArchivedSemType::Boolean => f32::from(node.boolean_values[cell_i]).is_nan(),
        ArchivedSemType::DateTime => f32::from(node.datetime_values[cell_i]).is_nan(),
        ArchivedSemType::Text => false,
    }
}

fn make_pb(len: u64, msg: &'static str, visible: bool) -> ProgressBar {
    if !visible {
        return ProgressBar::hidden();
    }
    let pb = ProgressBar::new(len);
    pb.set_style(
        ProgressStyle::default_bar()
            .template(
                "{msg}: {percent:>3}%|\
                 {bar:10}| {pos}/{len} \
                 [{elapsed}<{eta}, {per_sec}]",
            )
            .unwrap()
            .progress_chars("██ "),
    );
    pb.set_message(msg);
    pb
}

fn get_node(dataset: &Dataset, idx: i32) -> &ArchivedNode {
    let l = dataset.offsets[idx as usize] as usize;
    let r = dataset.offsets[(idx + 1) as usize] as usize;
    let bytes = &dataset.mmap[l..r];

    unsafe { rkyv::access_unchecked::<ArchivedNode>(bytes) }
}

fn get_p2f_edges(dataset: &Dataset, idx: i32) -> &ArchivedVec<ArchivedEdge> {
    let bytes = &dataset.p2f_adj_mmap[..];
    let p2f_adj = unsafe { rkyv::access_unchecked::<ArchivedAdj>(bytes) };
    &p2f_adj.adj[idx as usize]
}

fn get_text_emb(dataset: &Dataset, idx: i32, d_text: usize) -> &[bf16] {
    let (pref, text_emb, suf) = unsafe { dataset.text_mmap.align_to::<bf16>() };
    assert!(pref.is_empty() && suf.is_empty());
    &text_emb[(idx as usize) * d_text..(idx as usize + 1) * d_text]
}

#[derive(Parser)]
pub struct Cli {
    #[arg(default_value = "rel-f1")]
    db_name: String,
    #[arg(long)]
    pre_dir: String,
    #[arg(default_value = "128")]
    bs: usize,
    #[arg(default_value = "1024")]
    seq_len: usize,
    #[arg(default_value = "1000")]
    num_trials: usize,
}

pub fn main(cli: Cli) {
    let tic = Instant::now();
    let sampler = Sampler::new_impl(
        vec![(cli.db_name.clone(), String::new(), 0, 100000)],
        0,
        0,
        1,
        vec![128],
        vec![16],
        0,
        10,
        vec![false],
        0.5,
        "all-MiniLM-L12-v2",
        cli.pre_dir.clone(),
        384,
        0,
        0,
        vec![0_i32],
        vec![Vec::<i32>::new()],
        vec![None],
        -1,
        false,
        false,
        0,
        true,
        false,
        1.0,
        None,
        5,
        false,
        false,
        false,
        false,
        false,
    );
    println!("Sampler loaded in {:?}", tic.elapsed());

    let mut sum = 0;
    let mut sum_sq = 0;
    let mut rng = rand::rng();
    let cfg = sampler.default_config();
    for _ in 0..cli.num_trials {
        let tic = Instant::now();
        let batch_idx = rng.random_range(0..sampler.len(cli.bs));
        let _vecs = sampler.batch(Some(batch_idx), 0, cli.bs, cli.seq_len, &cfg);
        let elapsed = tic.elapsed().as_millis();
        sum += elapsed;
        sum_sq += elapsed * elapsed;
    }
    let mean = sum as f64 / cli.num_trials as f64;
    let std = (sum_sq as f64 / cli.num_trials as f64 - mean * mean).sqrt();
    println!("Mean: {} ms,\tStd: {} ms", mean, std);
}
