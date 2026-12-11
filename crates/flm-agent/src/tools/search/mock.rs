#![forbid(unsafe_code)]
//! In-memory mock search provider for offline testing and golden transcripts.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use crate::tools::search::provider::{SearchFuture, SearchResult, WebSearchProvider};

/// Mock web search provider maintaining configurable query responses and recording invocation history.
#[derive(Debug, Clone, Default)]
pub struct MockSearchProvider {
    query_map: Arc<Mutex<HashMap<String, Vec<SearchResult>>>>,
    default_results: Arc<Mutex<Vec<SearchResult>>>,
    recorded_queries: Arc<Mutex<Vec<(String, usize)>>>,
}

impl MockSearchProvider {
    /// Creates an empty mock search provider.
    #[must_use]
    pub fn new() -> Self {
        Self {
            query_map: Arc::new(Mutex::new(HashMap::new())),
            default_results: Arc::new(Mutex::new(Vec::new())),
            recorded_queries: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Creates a mock search provider initialized with default results.
    #[must_use]
    pub fn with_default_results(results: Vec<SearchResult>) -> Self {
        Self {
            query_map: Arc::new(Mutex::new(HashMap::new())),
            default_results: Arc::new(Mutex::new(results)),
            recorded_queries: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Adds canned search results for a specific query string.
    pub fn add_query_results(&self, query: &str, results: Vec<SearchResult>) {
        let mut map = lock_unpoisoned(&self.query_map);
        let key = query.trim().to_ascii_lowercase();
        if map.insert(key, results).is_some() {
            tracing::trace!("updated query results in mock provider");
        }
    }

    /// Sets default search results returned when no query match is found.
    pub fn set_default_results(&self, results: Vec<SearchResult>) {
        let mut lock = lock_unpoisoned(&self.default_results);
        *lock = results;
    }

    /// Returns a copy of all recorded search queries `(query, limit)`.
    #[must_use]
    pub fn recorded_queries(&self) -> Vec<(String, usize)> {
        let lock = lock_unpoisoned(&self.recorded_queries);
        lock.clone()
    }

    /// Clears recorded queries history.
    pub fn clear_recorded(&self) {
        let mut lock = lock_unpoisoned(&self.recorded_queries);
        lock.clear();
    }
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| {
        tracing::warn!("MockSearchProvider mutex poisoned; recovering inner guard");
        poisoned.into_inner()
    })
}

impl WebSearchProvider for MockSearchProvider {
    fn search<'a>(&'a self, query: &'a str, limit: usize) -> SearchFuture<'a> {
        let clean_key = query.trim().to_ascii_lowercase();
        {
            let mut rec = lock_unpoisoned(&self.recorded_queries);
            rec.push((query.to_owned(), limit));
        }

        let map = lock_unpoisoned(&self.query_map);
        let results = if let Some(matched) = map.get(&clean_key) {
            matched.iter().take(limit).cloned().collect()
        } else {
            let defaults = lock_unpoisoned(&self.default_results);
            let res = defaults.iter().take(limit).cloned().collect();
            drop(defaults);
            res
        };
        drop(map);

        Box::pin(std::future::ready(Ok(results)))
    }
}
