import { writable, get } from 'svelte/store';
import { apiFetch, getImageBaseUrl } from '../utils/fetch';
import { userTracker } from '../utils/userTracking.js';

export const searchStore = writable({
  query: '',
  results: [],
  filters: {},
  currentSearchMode: 'textual',
  showFilters: false,
  exportEnabled: false,
  loading: false,
  error: null,
  page: 1,
  pageSize: 20,
  hasMore: false,
  totalCount: null,
  totalPages: null,
  hybridWeights: { textual: 0.33, visual: 0.33, keyword: 0.34 },
});

// Hybrid search weights in a URL, as "textual,visual,keyword", e.g. "0.5,0.2,0.3",
// so that changing them is a new search and a link reproduces them.
const WEIGHT_KEYS = ['textual', 'visual', 'keyword'];

export function formatHybridWeights(weights) {
  return WEIGHT_KEYS.map(key => Number(weights?.[key] ?? 0).toFixed(2)).join(',');
}

export function parseHybridWeights(text) {
  const values = (text || '').split(',').map(Number);
  if (values.length !== WEIGHT_KEYS.length || values.some(v => !Number.isFinite(v) || v < 0)) {
    return null;
  }
  return Object.fromEntries(WEIGHT_KEYS.map((key, i) => [key, values[i]]));
}

export const searchActions = {
  setQuery: (query) => {
    searchStore.update(store => ({
      ...store,
      query
    }));
  },

  setSearchMode: (mode) => {
    searchStore.update(store => ({
      ...store,
      currentSearchMode: mode,
      results: [],
      error: null,
      page: 1,
      hasMore: false,
      totalCount: null,
      totalPages: null,
    }));
  },

  setHybridWeights: (weights) => {
    searchStore.update(store => ({
      ...store,
      hybridWeights: {
        ...store.hybridWeights,
        ...weights
      }
    }));
  },

  toggleFilters: () => {
    searchStore.update(store => ({
      ...store,
      showFilters: !store.showFilters
    }));
  },

  toggleExportEnabled: () => {
    searchStore.update(store => ({
      ...store,
      exportEnabled: !store.exportEnabled,
    }));
  },

  setPageSize: (pageSize) => {
    searchStore.update(store => ({
      ...store,
      pageSize
    }));
  },

  updateFilters: (newFilters) => {
    searchStore.update(store => ({
      ...store,
      filters: {
        ...store.filters,
        ...newFilters
      },
    }));
  },

  reset: () => {
    searchStore.set({
      query: '',
      filters: {},
      results: [],
      currentSearchMode: 'textual',
      loading: false,
      error: null,
      showFilters: false,
      page: 1,
      pageSize: 20,
      hasMore: false,
      exportEnabled: false,
      totalCount: null,
      totalPages: null,
    });
  },

  performSearch: async () => {
    await searchActions.goToPage(1, { isNewSearch: true });
  },

  goToPage: async (pageNumber, options = {}) => {
    const { isNewSearch = false } = options;
    const currentStore = get(searchStore);

    if (currentStore.loading || !currentStore.query.trim()) return;

    searchStore.update(store => ({
      ...store,
      results: [],
      loading: true,
      error: null,
      page: pageNumber
    }));

    try {
      const { query, filters, currentSearchMode } = get(searchStore)
      const body = { query, filters, searchType: currentSearchMode, page: pageNumber };
      if (currentSearchMode === 'hybrid_weights') {
        body.weights = get(searchStore).hybridWeights;
      }

      const responseData = await apiFetch('/search/', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
      });

      const imageBase = getImageBaseUrl();
      const results = (responseData.results || []).map(result => ({
        ...result,
        jpeg: result.jpeg && typeof result.jpeg === 'string'
              ? `${imageBase}/${result.jpeg.split('/').slice(-2).join('/')}`
              : null
      }));

      searchStore.update(store => ({
        ...store,
        results,
        loading: false,
        hasMore: responseData.pagination.hasNextPage,
        totalCount: responseData.pagination.totalCount,
        totalPages: responseData.pagination.totalPages
      }));

      if (isNewSearch && userTracker.hasConsent()) {
        userTracker.logSearch(query, currentSearchMode, filters);
      }
    } catch (err) {
      console.error('Search error in store:', err);
      searchStore.update(store => ({
        ...store,
        error: err?.message === 'Request timed out' ? 'Search timed out. Please try again or try a different search.' : (err.message || 'Search failed'),
        loading: false,
        results: [],
        hasMore: false,
        totalCount: null,
        totalPages: null
      }));
    }
  }
};
