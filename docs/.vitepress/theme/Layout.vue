<script setup lang="ts">
import { useData } from 'vitepress'
import CourseProgress from './CourseProgress.vue'
import DefaultTheme from 'vitepress/theme'
import FocusTimer from './FocusTimer.vue'
import PanelToggles from './PanelToggles.vue'

const { frontmatter } = useData()
const { Layout } = DefaultTheme
</script>

<template>
  <Layout>
    <template #doc-footer-before>
      <CourseProgress v-if="frontmatter.courseIndex != null" :index="frontmatter.courseIndex" />
    </template>
    <template #layout-bottom>
      <PanelToggles />
      <FocusTimer />
    </template>
  </Layout>
</template>
