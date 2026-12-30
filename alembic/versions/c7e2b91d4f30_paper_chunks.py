"""Passages for the built-in search

Revision ID: c7e2b91d4f30
Revises: a3c51f0e7b22
Create Date: 2026-12-30 00:40:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = 'c7e2b91d4f30'
down_revision: Union[str, Sequence[str], None] = 'a3c51f0e7b22'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'paper_chunks',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('paper_id', sa.Integer(), nullable=False),
        sa.Column('doc_id', sa.Text(), nullable=False),
        sa.Column('page_number', sa.Integer(), nullable=False),
        sa.Column('text', sa.Text(), nullable=False),
        sa.Column('embedding', postgresql.ARRAY(sa.REAL()), nullable=False),
        sa.ForeignKeyConstraint(['paper_id'], ['papers.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_paper_chunks_paper_id', 'paper_chunks', ['paper_id'])
    op.create_index('ix_paper_chunks_doc_id', 'paper_chunks', ['doc_id'])
    op.create_index('ix_paper_chunks_words', 'paper_chunks', [sa.text("to_tsvector('english', text)")],
                    postgresql_using='gin')


def downgrade() -> None:
    op.drop_table('paper_chunks')
