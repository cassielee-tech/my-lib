<script setup lang="ts">
import { useData, withBase } from 'vitepress'
import CourseProgress from './CourseProgress.vue'
import DefaultTheme from 'vitepress/theme'
import FocusTimer from './FocusTimer.vue'
import PanelToggles from './PanelToggles.vue'

const { frontmatter } = useData()
const { Layout } = DefaultTheme
</script>

<template>
  <Layout>
    <template #nav-bar-title-before>
      <img :src="withBase('/favicon.svg')" width="30" height="30" alt="" class="notebook-logo">
    </template>
    <template #home-hero-image>
      <img :src="withBase('/images/cassie-notebook.webp')" class="notebook-art"
        width="1140" height="475" alt="柴犬趴在摊开的笔记本和咖啡杯旁打盹">
    </template>
    <template #doc-footer-before>
      <CourseProgress v-if="frontmatter.courseIndex != null" :index="frontmatter.courseIndex" />
    </template>
    <template #layout-bottom>
      <PanelToggles />
      <FocusTimer />
    </template>
  </Layout>
</template>
