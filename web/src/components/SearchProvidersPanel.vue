<script setup lang="ts">
import { NButton, NCard, NDrawer, NDrawerContent, NInput, NSelect, NTag, useMessage } from 'naive-ui'
import { Eye, EyeOff, Plus, Search, Trash2 } from 'lucide-vue-next'
import { computed, onMounted, reactive, ref } from 'vue'
import api from '@/api'
import tavilyIcon from '@lobehub/icons-static-svg/icons/tavily.svg'
import exaIcon from '@lobehub/icons-static-svg/icons/exa.svg'
import firecrawlIcon from '@lobehub/icons-static-svg/icons/firecrawl.svg'
import jinaIcon from '@lobehub/icons-static-svg/icons/jina.svg'
import braveIcon from '@lobehub/icons-static-svg/icons/brave.svg'
import bochaIcon from '@lobehub/icons-static-svg/icons/bocha.svg'

interface KeyItem {
  id: number
  masked: string
  cooldown_seconds: number
  last_error: string | null
  calls: number
  failures: number
}

interface SearchProvider {
  alias: string
  kind: string
  keys: KeyItem[]
  tools: string[]
}

interface KindInfo {
  kind: string
  label: string
  capabilities: string[]
  unit: string | null
}

const message = useMessage()
const providers = ref<SearchProvider[]>([])
const kinds = ref<KindInfo[]>([])
const loading = ref(false)
const revealed = reactive<Record<number, string>>({})
const keyDrafts = reactive<Record<string, string>>({})
const addDrawerOpen = ref(false)
const deleting = ref<SearchProvider | null>(null)
const addForm = reactive({ kind: 'tavily', alias: '', keys: '' })

const icons: Record<string, string> = {
  tavily: tavilyIcon, exa: exaIcon, firecrawl: firecrawlIcon, jina: jinaIcon, brave: braveIcon, bocha: bochaIcon,
}
const capabilityLabels: Record<string, string> = { search: '搜索', fetch: '网页提取' }
const toolLabels: Record<string, string> = { web_search: '搜索', web_fetch: '网页提取' }

const kindOptions = computed(() => kinds.value.map(k => ({
  label: `${k.label}（${k.capabilities.map(c => capabilityLabels[c]).join(' / ')}）`,
  value: k.kind,
})))
const count = computed(() => providers.value.length)

function kindInfo(kind: string) {
  return kinds.value.find(k => k.kind === kind)
}

function splitKeys(raw: string) {
  return raw.split(/[\s,]+/).map(k => k.trim()).filter(Boolean)
}

function errorText(error: any, fallback: string) {
  return error?.response?.data?.reason ?? error?.response?.data?.message ?? fallback
}

async function load() {
  loading.value = true
  try {
    const { data } = await api.get('/search-providers')
    providers.value = data.providers
    kinds.value = data.kinds
  } catch (error: any) {
    message.error(errorText(error, '加载搜索服务商失败'))
  } finally {
    loading.value = false
  }
}

function openAddDrawer() {
  addForm.kind = 'tavily'
  addForm.alias = ''
  addForm.keys = ''
  addDrawerOpen.value = true
}

async function create() {
  try {
    const { data } = await api.post('/search-providers', {
      kind: addForm.kind,
      alias: addForm.alias.trim() || addForm.kind,
      api_keys: splitKeys(addForm.keys),
    })
    message.success(data.message)
    addDrawerOpen.value = false
    await load()
  } catch (error: any) {
    message.error(errorText(error, '添加搜索服务商失败'))
  }
}

async function addKeys(provider: SearchProvider) {
  try {
    const { data } = await api.post(`/search-providers/${encodeURIComponent(provider.alias)}/keys`, {
      api_keys: splitKeys(keyDrafts[provider.alias] ?? ''),
    })
    message.success(data.message)
    keyDrafts[provider.alias] = ''
    await load()
  } catch (error: any) {
    message.error(errorText(error, '添加 Key 失败'))
  }
}

async function toggleReveal(provider: SearchProvider, key: KeyItem) {
  if (key.id in revealed) {
    delete revealed[key.id]
    return
  }
  try {
    const { data } = await api.get(`/search-providers/${encodeURIComponent(provider.alias)}/keys/${key.id}`)
    revealed[key.id] = data.api_key
  } catch (error: any) {
    message.error(errorText(error, '获取 Key 失败'))
  }
}

async function removeKey(provider: SearchProvider, key: KeyItem) {
  try {
    await api.delete(`/search-providers/${encodeURIComponent(provider.alias)}/keys/${key.id}`)
    delete revealed[key.id]
    await load()
  } catch (error: any) {
    message.error(errorText(error, '删除 Key 失败'))
  }
}

async function removeProvider() {
  if (!deleting.value) return
  try {
    const { data } = await api.delete(`/search-providers/${encodeURIComponent(deleting.value.alias)}`)
    message.success(data.message)
    deleting.value = null
    await load()
  } catch (error: any) {
    message.error(errorText(error, '删除搜索服务商失败'))
  }
}

defineExpose({ openAddDrawer, count })
onMounted(load)
</script>

<template>
  <div class="search-grid">
    <NCard v-for="provider in providers" :key="provider.alias" class="search-card glass-panel-heavy" :bordered="false">
      <div class="search-card__top">
        <div class="search-title">
          <div class="search-badge">
            <img v-if="icons[provider.kind]" :src="icons[provider.kind]" :alt="provider.kind" />
            <Search v-else :size="20" />
          </div>
          <div>
            <div class="search-name-row">
              <h2>{{ provider.alias }}</h2>
              <NTag v-for="tool in provider.tools" :key="tool" size="small" round :bordered="false" type="success">
                {{ toolLabels[tool] ?? tool }}
              </NTag>
            </div>
            <p class="search-kind">
              {{ kindInfo(provider.kind)?.label ?? provider.kind }}
              · {{ kindInfo(provider.kind)?.capabilities.map(c => capabilityLabels[c]).join(' / ') }}
            </p>
          </div>
        </div>
        <NButton quaternary circle @click="deleting = provider">
          <template #icon><Trash2 :size="18" /></template>
        </NButton>
      </div>

      <div class="key-list">
        <div v-for="key in provider.keys" :key="key.id" class="key-row">
          <button class="key-value" type="button" @click="toggleReveal(provider, key)">
            <span>{{ key.id in revealed ? revealed[key.id] : key.masked }}</span>
            <component :is="key.id in revealed ? EyeOff : Eye" :size="15" />
          </button>
          <span class="key-stats">24h {{ key.calls }} 次<span v-if="key.failures" class="key-failures"> · {{ key.failures }} 失败</span></span>
          <NTag v-if="key.cooldown_seconds" size="small" :bordered="false" type="warning" :title="key.last_error ?? ''">
            冷却 {{ key.cooldown_seconds }}s · {{ key.last_error }}
          </NTag>
          <NTag v-else size="small" :bordered="false" type="success">可用</NTag>
          <NButton quaternary circle size="small" @click="removeKey(provider, key)">
            <template #icon><Trash2 :size="15" /></template>
          </NButton>
        </div>
        <p v-if="!provider.keys.length" class="muted">没有 Key，该服务商不会被使用</p>
      </div>

      <div class="key-add">
        <NInput v-model:value="keyDrafts[provider.alias]" type="password" show-password-on="click" placeholder="添加 Key，多个用空格或逗号分隔" />
        <NButton :disabled="!keyDrafts[provider.alias]?.trim()" @click="addKeys(provider)">
          <template #icon><Plus :size="16" /></template>
          添加
        </NButton>
      </div>
    </NCard>

    <div v-if="!loading && providers.length === 0" class="search-empty glass-panel-heavy">暂无搜索服务商</div>

    <NDrawer v-model:show="addDrawerOpen" placement="right" :width="440">
      <NDrawerContent title="添加搜索服务商" closable>
        <div class="drawer-form">
          <label class="field-label">
            <span>类型</span>
            <NSelect v-model:value="addForm.kind" :options="kindOptions" />
          </label>
          <label class="field-label">
            <span>名称</span>
            <NInput v-model:value="addForm.alias" :placeholder="addForm.kind" />
          </label>
          <label class="field-label">
            <span>API Key（每行一个）</span>
            <NInput v-model:value="addForm.keys" type="textarea" :autosize="{ minRows: 3, maxRows: 10 }" />
          </label>
          <p class="drawer-tip">多个 Key 轮流使用；某个 Key 报错（鉴权失败、额度用尽、限流、超时）时自动换下一个，并暂停该 Key 一段时间。</p>
        </div>
        <template #footer>
          <div class="drawer-footer">
            <NButton @click="addDrawerOpen = false">取消</NButton>
            <NButton type="primary" :disabled="!splitKeys(addForm.keys).length" @click="create">创建</NButton>
          </div>
        </template>
      </NDrawerContent>
    </NDrawer>

    <NDrawer :show="deleting !== null" placement="right" :width="380" @update:show="v => { if (!v) deleting = null }">
      <NDrawerContent title="确认删除" closable>
        <p v-if="deleting" class="delete-text">删除搜索服务商 `{{ deleting.alias }}` 及其全部 Key？若仍被工具选择，后端会拒绝删除。</p>
        <template #footer>
          <div class="drawer-footer">
            <NButton @click="deleting = null">取消</NButton>
            <NButton type="error" @click="removeProvider">确认删除</NButton>
          </div>
        </template>
      </NDrawerContent>
    </NDrawer>
  </div>
</template>

<style scoped>
.search-grid {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.search-card {
  padding: 18px;
}

.search-card :deep(.n-card__content) {
  padding: 0;
}

.search-card__top {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
}

.search-title {
  display: flex;
  gap: 12px;
  min-width: 0;
}

.search-badge {
  width: 42px;
  height: 42px;
  border-radius: 14px;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  color: #fff;
  background: linear-gradient(135deg, #513fe0, #7c6bf0);
}

.search-badge img {
  width: 22px;
  height: 22px;
  filter: brightness(0) invert(1);
}

.search-name-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}

.search-name-row h2 {
  font-size: 1.08rem;
  font-weight: 600;
}

.search-kind {
  margin-top: 6px;
  opacity: 0.72;
}

.key-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
  margin-top: 16px;
  padding-top: 14px;
  border-top: 1px solid var(--glass-border);
}

.key-row {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto auto auto;
  align-items: center;
  gap: 10px;
}

.key-value {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
  padding: 0;
  border: 0;
  background: transparent;
  color: inherit;
  cursor: pointer;
  font-family: var(--font-mono);
  text-align: left;
  word-break: break-all;
}

.key-stats {
  font-size: 0.82rem;
  opacity: 0.7;
}

.key-failures {
  color: #d03050;
}

.key-add {
  display: flex;
  gap: 8px;
  margin-top: 12px;
}

.muted {
  opacity: 0.6;
}

.search-empty {
  padding: 48px;
  text-align: center;
  opacity: 0.65;
}

.drawer-form {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.field-label {
  display: flex;
  flex-direction: column;
  gap: 8px;
  font-weight: 500;
}

.drawer-tip {
  font-size: 0.88rem;
  opacity: 0.7;
}

.drawer-footer {
  display: flex;
  justify-content: flex-end;
  gap: 10px;
  width: 100%;
}

.delete-text {
  line-height: 1.6;
}

@media (max-width: 767px) {
  .key-row {
    grid-template-columns: minmax(0, 1fr) auto;
  }
}
</style>
