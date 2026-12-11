//! Tracks which frontmatter declarations a unit's body actually references.

use super::{Header, contains_ident};
use crate::{
    directive::Directive,
    error::{Error, ErrorKind, Result},
};

/// The declarations of one unit that its body has not mentioned yet.
///
/// An unreferenced declaration is always a defect: either the body lost the code that
/// used it, or the declaration outlived its purpose and every caller is now passing a
/// value into a void. There is no per-item or file-wide suppression — remove unused
/// declarations from the frontmatter instead.
///
/// Tracks references in an indexed `Vec<bool>` paired with `declared` so scanning code
/// segments allocates nothing per identifier hit and skips declarations that have already
/// been referenced.
#[derive(Debug)]
pub(crate) struct Unreferenced<'h> {
    /// Every declared name in declaration order (`types:` first, then `params:`).
    declared: Vec<&'h str>,
    /// `true` once the declaration at index `i` is referenced in code or a directive.
    referenced: Vec<bool>,
    /// Count of declarations not yet marked referenced; allows O(1) early exit per line.
    remaining: usize,
    /// Standalone comment state used only by direct line-wise unit tests.
    #[cfg(test)]
    comment_state: crate::comment::CommentState,
}

impl<'h> Unreferenced<'h> {
    /// Starts with every declaration of `header` outstanding.
    ///
    /// Exported symbolic unit enum definitions (`types: - Mode = enum(Fast, Slow)`) are named
    /// nominal types (mirroring `md-tmpl`) rather than caller-supplied parameters, so they are
    /// never rejected as unused when defined in shared type-library fragments. Every caller
    /// parameter (`params:`, GPU `types:`, `overrides:`) and every `consts:` entry MUST be
    /// referenced in the body, in frontmatter expressions, or by an included fragment's `requires:`.
    pub(crate) fn of(header: &'h Header) -> Self {
        let declared = header.declared_names();
        let referenced: Vec<bool> = declared
            .iter()
            .map(|&name| {
                header.enums.contains_key(name) || header.frontmatter_used_consts.contains(name)
            })
            .collect();
        let remaining = referenced.iter().filter(|&&r| !r).count();
        Self {
            declared,
            referenced,
            remaining,
            #[cfg(test)]
            comment_state: crate::comment::CommentState::new(),
        }
    }

    /// Marks declarations consumed via an included fragment's `requires:` contract as referenced,
    /// matching `RequiredItemKind` strictly against the corresponding frontmatter section so
    /// single-letter declarations (`types: - T` vs `consts: - T`) cannot cross-match.
    pub(crate) fn note_include_requirements(
        &mut self,
        header: &Header,
        reqs: &[super::IncludeRequirement],
    ) {
        for req in reqs {
            let matches_section = match req.kind {
                super::RequiredItemKind::Alias => header.types.contains_key(&req.name),
                super::RequiredItemKind::Const => {
                    header.consts.contains_key(&req.name)
                        || header.params.contains_key(&req.name)
                        || header.overrides.contains_key(&req.name)
                }
                super::RequiredItemKind::Fn
                | super::RequiredItemKind::Struct
                | super::RequiredItemKind::Var(_) => false,
            };
            if matches_section {
                self.mark_referenced(&req.name);
            }
        }
    }

    /// Marks `ident` as referenced if it is one of this unit's declarations.
    fn mark_referenced(&mut self, ident: &str) {
        if let Some(idx) = self.declared.iter().position(|&decl| decl == ident)
            && let Some(slot) = self.referenced.get_mut(idx)
            && !*slot
        {
            *slot = true;
            self.remaining = self.remaining.saturating_sub(1);
        }
    }

    /// Notes a comment-stripped WGSL code segment from [`crate::walk`].
    ///
    /// Reuses the caller's single [`crate::comment::CommentState`] pass and skips any
    /// declaration that has already been marked referenced.
    pub(crate) fn note_code_segment(&mut self, code: &str) {
        if self.remaining == 0 {
            return;
        }
        for (idx, &decl) in self.declared.iter().enumerate() {
            if self.referenced.get(idx).copied().unwrap_or(true) {
                continue;
            }
            if contains_ident(code, decl) {
                if let Some(slot) = self.referenced.get_mut(idx) {
                    *slot = true;
                    self.remaining = self.remaining.saturating_sub(1);
                }
                if self.remaining == 0 {
                    return;
                }
            }
        }
    }

    /// Standalone line-wise helper for unit tests calling `Unreferenced` directly.
    #[cfg(test)]
    pub(crate) fn note_source(&mut self, line: &str) {
        let mut state = self.comment_state;
        state.for_each_code_segment(line, |seg| self.note_code_segment(seg));
        self.comment_state = state;
    }

    /// Notes every declaration referenced by a directive.
    pub(crate) fn note_directive(&mut self, directive: &Directive<'_>) {
        directive.for_each_reference(&mut |referenced| {
            self.mark_referenced(referenced);
        });
    }

    /// Reports the first unreferenced declaration.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::UnusedParam`] at the declaration's own line.
    pub(crate) fn finish(self, unit: &str, header: &Header) -> Result<()> {
        for (&name, &was_referenced) in self.declared.iter().zip(&self.referenced) {
            if !was_referenced {
                let line = header.declaration_line(name).unwrap_or(header.end_line);
                return Err(Error::new(
                    unit,
                    line,
                    ErrorKind::UnusedParam {
                        name: name.to_owned(),
                    },
                ));
            }
        }
        Ok(())
    }
}
