<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { withBase } from 'vitepress'
import { mainline, stages } from '../course'

const props = defineProps<{ index?: number }>()
const lesson = computed(() => props.index == null ? null : mainline[props.index])
const done = ref(new Set<string>())
const next = computed(() => mainline.find(item => !done.value.has(item.link)))
const saved = ref(true)
const key = 'my-lib:course:'

// 按路径单独存储，调整章节顺序或在多个标签页学习都不会覆盖其他课的记录。
function loadProgress() {
  try {
    done.value = new Set(mainline.filter(item => localStorage.getItem(key + item.link) === '1')
      .map(item => item.link))
  } catch {
    saved.value = false
  }
}

function toggle(link: string) {
  const checked = !done.value.has(link)
  if (checked) done.value.add(link)
  else done.value.delete(link)
  try {
    if (checked) localStorage.setItem(key + link, '1')
    else localStorage.removeItem(key + link)
  } catch {
    saved.value = false
  }
}

onMounted(() => {
  loadProgress()
  window.addEventListener('storage', loadProgress)
})
onUnmounted(() => window.removeEventListener('storage', loadProgress))
</script>

<template>
  <div class="course">
    <div v-if="lesson" class="lesson">
      <a :href="withBase('/learning-path#course')">主线 {{ lesson.stage + 1 }}/{{ stages.length }} · {{ stages[lesson.stage].title }}</a>
      <label>
        <input type="checkbox" :checked="done.has(lesson.link)" @change="toggle(lesson.link)">
        本节已完成
      </label>
    </div>
    <template v-else>
      <div class="resume">
        <div class="meter">
          <span aria-live="polite">已完成 {{ done.size }} / {{ mainline.length }} 节</span>
          <progress :value="done.size" :max="mainline.length" aria-label="主线完成进度" />
        </div>
        <a v-if="next" :href="withBase(next.link)">
          {{ done.size ? '继续学习' : '开始学习' }} · {{ stages[next.stage].title }} · {{ next.text }} →
        </a>
        <strong v-else>主线已完成</strong>
      </div>
      <p class="note">展开阶段可逐节勾选。进度只保存在当前浏览器，继续学习会打开第一节未完成的课。</p>
      <details v-for="(stage, i) in stages" :key="stage.title">
        <summary>
          <span class="count">{{ stage.required.filter(item => done.has(item.link)).length }} / {{ stage.required.length }}</span>
          {{ i + 1 }} · {{ stage.title }}
          <span class="goal">{{ stage.goal }}</span>
        </summary>
        <div v-for="item in stage.required" :key="item.link" class="row">
          <input type="checkbox" :aria-label="'已完成' + item.text" :checked="done.has(item.link)" @change="toggle(item.link)">
          <a :href="withBase(item.link)">{{ item.text }}</a>
        </div>
      </details>
    </template>
    <span v-if="!saved" class="note">浏览器限制了本地存储，进度无法保存。</span>
  </div>
</template>

<style scoped>
.course { margin: 16px 0 24px; }
.lesson, .resume {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 20px;
  align-items: center;
  justify-content: space-between;
  padding: 14px 18px;
  border-radius: 12px;
  background: var(--vp-c-brand-soft);
}
.lesson a, .resume a { color: var(--vp-c-brand-1); font-weight: 600; }
.lesson, .row, summary { line-height: 1.6; }
label, .row { display: flex; align-items: center; }
label, summary, input { cursor: pointer; }
.course input { flex: none; width: 17px; height: 17px; margin: 0 10px 0 0; accent-color: var(--vp-c-brand-1); }
.meter { display: grid; gap: 6px; font-size: 14px; }
progress { height: 8px; accent-color: var(--vp-c-brand-1); }
.course .note, .count, .goal { font-size: 14px; color: var(--vp-c-text-2); font-weight: 400; }
.course details { border-radius: 0; border-bottom: 1px solid var(--vp-c-divider); padding-bottom: 12px; }
summary { padding: 14px 0 2px; font-weight: 650; }
summary:hover, details[open] summary { color: var(--vp-c-brand-1); }
.count { float: right; margin-left: 8px; font-variant-numeric: tabular-nums; }
.goal { display: block; margin: 4px 0 0 19px; }
.row { padding: 6px 0 6px 19px; }
</style>
